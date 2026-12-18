import argparse
import gc
import json
import math
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.constants import MAX_ETOPO_PATCH_Z_LEVEL
from terrain_higan.etopo.patch_mean_pdf import load_patch_mean_pdf
from terrain_higan.etopo.dataloader import _discover_shards
from terrain_higan.projects.zn_map_upscaler.analyze_input_maps import analyze_input_maps
from terrain_higan.projects.zn_map_upscaler.config import (
    DEFAULT_MEASURED_INTERPOLATION_LOSS_WEIGHT, Z_LEVEL_CONFIGS, ZnUpscalerConfig,
)
from terrain_higan.projects.zn_map_upscaler.fabdem_references import (
    FabdemCoverage, FabdemReferencePatchesStage, measured_elevation_bounds,
)
from terrain_higan.projects.zn_map_upscaler.generate_input_maps import generate_maps
from terrain_higan.models.patch_critic import CRITIC_PATCH_CHANNELS, CriticPatchFeatures, PatchCritic
from terrain_higan.projects.zn_map_upscaler.models import UpscalerCalibration, ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.reference_patches import load_configured_refiner, reference_patch_batches
from terrain_higan.training.patch_calibration import (
    DEFAULT_SAMPLE_SIZE, NOISE_SEED, generate_patch_calibration, load_patch_calibration,
)
from terrain_higan.training.checkpoints import BestWeightsCheckpoint
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.real_patches import SelectRealPatchesStage
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.zn_map_upscaler.profiling import (
    ProfiledStage,
    run_training_loop,
    validate_profile_device,
)
from terrain_higan.projects.zn_map_upscaler.save import (
    load_zn_map_upscaler, save_zn_map_upscaler, save_zn_map_upscaler_checkpoint,
)
from terrain_higan.projects.zn_map_upscaler.stages import (
    MaterializedInputMapStage,
    RefineReferencePatchesStage,
    ZnUpscalerLargeMapPreviewStage,
    ZnUpscalerLossTrendStage,
    ZnUpscalerStepData,
    ZnUpscalerTensorBoardStage,
    ZnUpscalerTrainStage,
)
from terrain_higan.tensorboard_utils.tensorboard_helpers import VALID_RUN_MARKER_FILE
from terrain_higan.training import TrainingContext, TrainingLoop


def train_zn_map_upscaler(config: ZnUpscalerConfig) -> None:
    _train_and_save(config)
    if config.profile_only:
        return
    # Drop training models, optimizers, loop batches, and prefetchers before inference.
    gc.collect()
    device = torch.device(config.device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    materialize_trained_maps(config, device)


def _train_and_save(config: ZnUpscalerConfig) -> None:
    validate_profile_device(config)
    device = torch.device(config.device)
    reference_config = {}
    refiner = None
    if config.uses_main_refiner or (config.critic_interpolation_loss_weight and not config.use_fabdem_references):
        refiner, refiner_path = load_configured_refiner(config, device=device)
        reference_config.update(refiner_path=refiner_path, refiner_z_level=config.refiner_z_level)
    probes = RandomHyperplanes(patch_size=config.patch_size, channels=CRITIC_PATCH_CHANNELS).to(device)

    patch_mean_pdf = None
    input_map_patch_mean_pdf = None
    if config.use_fabdem_references:
        fabdem_base_dir = config.fabdem_base_dir.resolve(strict=True)
        base_dir = config.base_dir.resolve(strict=True)
        analyze_training_input_maps(config, device)
        input_map_patch_mean_pdf = load_patch_mean_pdf(config.input_map_patch_mean_pdf_path, device=device)
        coverage_dir = config.analysis_dir / f"z{config.z_level}" / "fabdem_coverage" / config.run_dir.name
        reference_config.update(reference_source="fabdem_etopo", base_dir=base_dir, fabdem_base_dir=fabdem_base_dir,
                                reference_matching="mean_centered_pooled_patch_distance",
                                fabdem_reference_z_level=config.fabdem_reference_z_level,
                                etopo_reference_z_level=MAX_ETOPO_PATCH_Z_LEVEL,
                                fabdem_range_cap=config.uses_coarser_fabdem_references,
                                reference_parent_candidates_per_batch=config.reference_parent_candidates_per_batch,
                                elevation_bounds_source="measured_references",
                                fabdem_coverage_path=coverage_dir / "coverage.json")
        _calibrate_fabdem(config, input_map_patch_mean_pdf, device, coverage_dir)
        calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
    elif config.uses_main_refiner:
        reference_config["reference_source"] = "refiner"
        references = reference_patch_batches(
            config, sample_count=DEFAULT_SAMPLE_SIZE, device=device,
            seed=NOISE_SEED + config.z_level + 100, refiner=refiner,
        )
        print(f"Generating patch calibration from the z{config.refiner_z_level} main refiner for z{config.z_level}", flush=True)
        generate_patch_calibration(
            config.z_level, stats_dir=config.analysis_dir, device=device, batch_size=config.patches_per_batch,
            normalized_batches=(patches for patches, _ in references),
        )
        calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
    else:
        base_dir = config.base_dir.resolve(strict=True)
        pdf_path = config.patch_mean_pdf_path.resolve(strict=True)
        _discover_shards(base_dir, config.z_level, config.patch_size)
        patch_mean_pdf = load_patch_mean_pdf(pdf_path, device=device)
        reference_config.update(reference_source="real", base_dir=base_dir, patch_mean_pdf_path=pdf_path)
        try:
            calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
        except FileNotFoundError:
            calibration = None
        if (calibration is None or calibration.residual_geometric_mean is None
                or calibration.cardinal_difference_asinh_divisor is None
                or calibration.critic_difference_asinh_divisor is None):
            print(f"Generating patch calibration for z{config.z_level}", flush=True)
            generate_patch_calibration(config.z_level, base_dir=config.base_dir, stats_dir=config.analysis_dir, device=device)
            calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
    critic_divisor = calibration.critic_difference_asinh_divisor
    if calibration.patch_size != config.patch_size or critic_divisor is None or calibration.asinh.residual is None:
        raise ValueError(f"Expected calibrated {config.patch_size}x{config.patch_size} critic differences and residuals for z{config.z_level}")
    residual_geometric_mean = calibration.residual_geometric_mean
    if residual_geometric_mean is None or not 0 < residual_geometric_mean < float("inf"):
        raise ValueError(f"Expected a positive finite residual geometric mean for z{config.z_level}")
    model = ZnUpscalerModel(
        layer_specs=config.model_layer_specs,
        calibration=UpscalerCalibration.from_patch_calibration(calibration),
    ).to(device)
    if input_map_patch_mean_pdf is None:
        analyze_training_input_maps(config, device)
        input_map_patch_mean_pdf = load_patch_mean_pdf(config.input_map_patch_mean_pdf_path, device=device)
    _probe_model_save(model, config)
    critic = PatchCritic(config.critic_layer_specs).to(device)
    patch_features = CriticPatchFeatures(critic_divisor).to(device)
    model_optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.adam_betas)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=config.learning_rate, betas=config.adam_betas)
    if not config.profile_only:
        config.model_run_dir.mkdir(parents=True, exist_ok=True)
        training_config = asdict(config)
        training_config.update(reference_config, patch_calibration=asdict(calibration))
        (config.model_run_dir / "training_config.json").write_text(json.dumps(training_config, default=str, indent=2) + "\n")
        if patch_mean_pdf is not None:
            torch.save(patch_mean_pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    writer = SummaryWriter(config.run_dir)

    (config.run_dir / VALID_RUN_MARKER_FILE).touch()
    input_map_stage = None
    try:
        checkpoint_path = config.model_run_dir / "best_generator.safetensors"
        checkpoint = None if config.profile_only else BestWeightsCheckpoint(
            partial(save_zn_map_upscaler_checkpoint, model, checkpoint_path),
            path=checkpoint_path, start_step=50_000, metric="parent_mean_mse",
        )
        loss_trend = ZnUpscalerLossTrendStage(
            config.loss_lookback_steps, minimum_steps=config.minimum_steps,
        )
        input_map_stage = _make_input_map_stage(config, input_map_patch_mean_pdf, device)
        stages = [input_map_stage]
        interpolation_targets = None
        if config.use_fabdem_references:
            *loaders, references = _make_fabdem_stages(config, device)
            stages.extend((*loaders, references))
            interpolation_targets = references.interpolation_targets
        elif config.uses_main_refiner:
            stages.append(RefineReferencePatchesStage(refiner, augment_real_patches=config.augment_real_patches))
        else:
            stages.extend([
                PatchLoaderStage(
                    z_level=config.z_level, patch_size=config.patch_size,
                    patches_per_batch=config.input_maps_per_batch, target_attr="candidate_patches",
                    base_dir=base_dir, device=device,
                ),
                SelectRealPatchesStage(
                    augment_real_patches=config.augment_real_patches,
                    patch_mean_pdf=patch_mean_pdf, patches_per_batch=config.patches_per_batch,
                    central_fraction=config.inverse_pdf_weight_central_fraction,
                    cap_stddevs=config.inverse_pdf_weight_cap_stddevs,
                ),
            ])
        stages.extend([
            ZnUpscalerTrainStage(
                model=model,
                critic=critic,
                model_optimizer=model_optimizer,
                critic_optimizer=critic_optimizer,
                probes=probes,
                patch_size=config.patch_size,
                patches_per_batch=config.patches_per_batch,
                hyperplane_loss_weight=config.generator_hyperplane_loss_weight,
                critic_center_loss_weight=config.critic_center_loss_weight,
                critic_l1_loss_weight=config.critic_l1_loss_weight,
                critic_interpolation_loss_weight=config.critic_interpolation_loss_weight,
                refiner=refiner,
                interpolation_targets=interpolation_targets,
                parent_mean_loss_weight=config.generator_parent_mean_loss_weight,
                patch_features=patch_features,
                residual_geometric_mean=residual_geometric_mean,
                checkpoint=checkpoint,
            ),
            loss_trend,
            ZnUpscalerTensorBoardStage(
                writer,
                log_every_steps=config.log_every_steps,
                image_every_steps=config.image_every_steps,
                critic_extreme_patch_count=config.critic_extreme_patch_count,
                dct_patch_size=config.patch_size if config.uses_main_refiner or config.use_fabdem_references else None,
            ),
            ZnUpscalerLargeMapPreviewStage(
                writer,
                z_level=config.z_level,
                model=model,
                z0_pt2_path=config.z0_pt2_path,
                predecessor_model_paths=config.predecessor_model_paths,
                image_every_steps=config.image_every_steps,
                device=device,
                target_size=config.large_map_preview_target_size,
                z0_minimum_noise_size=config.z0_minimum_noise_size,
            ),
        ])
        loop = TrainingLoop(
            stages=[ProfiledStage(stage) for stage in stages] if config.profile else stages,
            step_data_factory=ZnUpscalerStepData,
            num_steps=config.num_steps,
        )
        run_training_loop(loop, config, should_continue=loss_trend.should_continue)
        if config.profile_only:
            print("Profiling complete; skipping checkpoint export and output-map materialization")
            return
        steps = loop.context.step_number
        export_step, export_score = steps, None
        if checkpoint is not None and checkpoint.selected_checkpoint is not None:
            export_step, export_score = checkpoint.selected_checkpoint
            model.load_state_dict(load_file(checkpoint_path))
            print(f"Exporting generator checkpoint from step {export_step:,}: {checkpoint_path}")
        training_state = {
            "steps": steps,
            "stopped_early": steps < config.num_steps,
            "export_step": export_step,
        }
        training_state["export_parent_mean_mse"] = export_score
        (config.model_run_dir / "training_state.json").write_text(json.dumps(training_state, indent=2) + "\n")
        model_path, pt2_path, onnx_path = save_zn_map_upscaler(model, config)
        print(f"Saved zn upscaler state dict: {model_path}")
        print(f"Exported zn upscaler PT2: {pt2_path}")
        print(f"Exported zn upscaler ONNX: {onnx_path}")
    finally:
        try:
            if input_map_stage is not None:
                input_map_stage.close()
        finally:
            writer.close()


def _make_input_map_stage(config, pdf, device):
    return MaterializedInputMapStage(
        maps_dir=config.maps_dir, z_level=config.z_level,
        source_level_name=config.predecessor_level_name, maps_per_batch=config.input_maps_per_batch,
        loading_workers=config.input_map_loading_workers, metric_patch_size=config.input_metric_patch_size,
        input_map_patch_mean_pdf=pdf, selected_patch_count=config.reference_parent_candidates_per_batch,
        inverse_pdf_weight_central_fraction=config.inverse_pdf_weight_central_fraction,
        inverse_pdf_weight_cap_stddevs=config.inverse_pdf_weight_cap_stddevs, device=device,
    )


def _make_fabdem_stages(config, device):
    loaders = []
    for z_level, base_dir, target_attr in (
        (config.fabdem_reference_z_level, config.fabdem_base_dir, "candidate_patches"),
        (MAX_ETOPO_PATCH_Z_LEVEL, config.base_dir, "etopo_candidate_patches"),
    ):
        paths = _discover_shards(base_dir, z_level, config.patch_size)
        available = sum(path.stat().st_size for path in paths) // (4 * config.patch_size ** 2)
        # A looping loader can cross the end of the shard set. Limit its batch
        # size so no source record can occur twice in the same candidate pool.
        if not available:
            raise ValueError(f"No z{z_level} reference patches in {base_dir}")
        loaders.append(PatchLoaderStage(
            z_level=z_level, patch_size=config.patch_size, patches_per_batch=min(config.input_maps_per_batch, available),
            target_attr=target_attr, base_dir=base_dir, device=device,
        ))
    references = FabdemReferencePatchesStage(
        parent_size=config.patch_size // 2, patches_per_batch=config.patches_per_batch,
        tolerance_m=config.reference_mean_tolerance_m,
        fabdem_min_mean_m=config.fabdem_min_mean_m, etopo_max_mean_m=config.etopo_max_mean_m,
        augment_real_patches=config.augment_real_patches,
        match_temperature_m=config.reference_match_temperature_m,
        scale_fabdem_ranges=config.uses_coarser_fabdem_references,
    )
    return *loaders, references


def _calibrate_fabdem(config, pdf, device, coverage_dir):
    print(f"Loading measured elevation bounds for z{config.z_level}", flush=True)
    elevation_bounds = measured_elevation_bounds(config)
    inputs = _make_input_map_stage(config, pdf, device)
    seed = NOISE_SEED + config.z_level + 100
    try:
        *loaders, references = _make_fabdem_stages(config, device)
        coverage = FabdemCoverage(references, device)

        def mixed_batches():
            # Budget batches at the target retained size so sparse coverage cannot extend calibration indefinitely.
            batch_count = math.ceil(DEFAULT_SAMPLE_SIZE / config.patches_per_batch)
            for step in range(1, batch_count + 1):
                context = TrainingContext(step, ZnUpscalerStepData())
                for stage in (inputs, *loaders, references):
                    stage.run(context)
                data = context.step_data
                coverage.update(data)
                if not data.skip_training:
                    yield data.real_patches, data.reference_input_patches

        print(f"Calibrating z{config.z_level} from z{config.fabdem_reference_z_level} FABDEM "
              f"and z{MAX_ETOPO_PATCH_Z_LEVEL} ETOPO references", flush=True)
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            generate_patch_calibration(
                config.z_level, stats_dir=config.analysis_dir, device=device, sample_size=DEFAULT_SAMPLE_SIZE,
                batch_size=config.patches_per_batch,
                normalized_batches=mixed_batches(), elevation_bounds=elevation_bounds,
            )
        coverage.save(coverage_dir, config.maps_dir, config.predecessor_level_name, seed=NOISE_SEED)
    finally:
        inputs.close()


def _probe_model_save(model: ZnUpscalerModel, config: ZnUpscalerConfig) -> None:
    with TemporaryDirectory() as temporary_dir:
        probe_paths = save_zn_map_upscaler(
            model,
            config,
            output_dir=Path(temporary_dir),
            update_latest=False,
        )
        for probe_path in probe_paths:
            if not probe_path.is_file() or probe_path.stat().st_size == 0:
                raise RuntimeError(f"Zn upscaler save probe did not write {probe_path}")
        load_zn_map_upscaler(probe_paths[0])


def analyze_training_input_maps(config: ZnUpscalerConfig, device: torch.device) -> None:
    analysis = analyze_input_maps(
        z_level=config.z_level,
        maps_dir=config.maps_dir,
        output_dir=config.analysis_dir / f"z{config.z_level}",
        source_level_name=config.predecessor_level_name,
        output_level_name=config.level_name,
        patch_size=config.input_metric_patch_size,
        device=device,
    )
    print(f"Saved {config.level_name} input-map PDF: {analysis.pdf_path}")


def materialize_trained_maps(config: ZnUpscalerConfig, device: torch.device) -> None:
    output_dir = config.output_map_dir
    source_dir = config.input_map_source_dir
    generated_sample_count = generate_maps(
        z_level=config.z_level,
        level_name=config.level_name,
        total_samples=config.input_map_total_samples,
        batch_size=config.input_map_generation_batch_size,
        file_batch_size=config.input_maps_per_batch,
        map_size=config.input_map_size,
        mode="rebuild",
        output_dir=output_dir,
        source_dir=source_dir,
        model_dir=config.model_dir,
        z0_model_path=config.z0_pt2_path,
        device=device,
        progress=True,
    )
    print(f"Materialized {generated_sample_count:,} {config.level_name} maps in {output_dir}")


def main(argv: list[str] | None = None) -> None:
    defaults = ZnUpscalerConfig()
    parser = argparse.ArgumentParser(description="Train one map-upscaler level")
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument(
        "--num-steps", type=int, default=defaults.num_steps,
        help=f"Training step cap (default {defaults.num_steps:,})",
    )
    parser.add_argument(
        "--input-maps-per-batch", type=int, default=defaults.input_maps_per_batch,
        help="Candidate count for predecessor maps and cap for each measured patch pool",
    )
    parser.add_argument(
        "--patches-per-batch", type=int, default=defaults.patches_per_batch,
        help="Selected patches per real/generated population for generator and critic training",
    )
    parser.add_argument("--input-map-loading-workers", type=int, default=defaults.input_map_loading_workers)
    parser.add_argument(
        "--input-map-generation-batch-size", type=int, default=defaults.input_map_generation_batch_size,
        help="Inference batch size for materializing maps after training",
    )
    parser.add_argument("--z-level", type=int, choices=range(1, len(Z_LEVEL_CONFIGS) + 1), default=defaults.z_level)
    parser.add_argument(
        "--critic-extreme-patch-count", type=int, default=16,
        help="Patches per highest/lowest real/fake critic-score image grid",
    )
    parser.add_argument(
        "--minimum-steps", type=int, default=defaults.minimum_steps,
        help="Minimum training steps before loss trends can stop training",
    )
    parser.add_argument(
        "--loss-lookback-steps", type=int, default=defaults.loss_lookback_steps,
        help="Steps per loss-mean window for early stopping (requires two complete windows)",
    )
    parser.add_argument("--profile", action="store_true", help="Capture CPU/CUDA training activity")
    parser.add_argument("--profile-wait-steps", type=int, default=20, help="Normal steps before profiler warmup")
    parser.add_argument("--profile-warmup-steps", type=int, default=3, help="Profiler warmup steps, discarded")
    parser.add_argument("--profile-active-steps", type=int, default=10, help="Steps retained in the trace")
    parser.add_argument("--profile-shapes", action="store_true", help="Record operator input shapes")
    parser.add_argument("--profile-memory", action="store_true", help="Record tensor allocations/deallocations")
    parser.add_argument("--profile-stacks", action="store_true", help="Record operator source call stacks")
    parser.add_argument("--profile-only", action="store_true", help="Stop after capture without saving trained models or rebuilding maps")
    parser.add_argument("--base-dir", type=Path, default=defaults.base_dir)
    parser.add_argument("--fabdem-base-dir", type=Path, default=defaults.fabdem_base_dir)
    parser.add_argument("--fabdem-references", action=argparse.BooleanOptionalAction,
                        help="Match FABDEM and z10 ETOPO references at z11–z20. Use --no-fabdem-references for main-refiner targets.")
    parser.add_argument("--reference-mean-tolerance-m", type=float, default=defaults.reference_mean_tolerance_m,
                        help="Maximum absolute parent-to-reference mean elevation difference in meters")
    parser.add_argument("--reference-match-temperature-m", type=float, default=defaults.reference_match_temperature_m,
                        help="RMSE temperature in meters for sampling initial real references (0 selects the best)")
    parser.add_argument("--fabdem-min-mean-m", type=float, default=defaults.fabdem_min_mean_m,
                        help="Minimum mean elevation in meters for both FABDEM and its matched parent")
    parser.add_argument("--etopo-max-mean-m", type=float, default=defaults.etopo_max_mean_m,
                        help="Maximum mean elevation in meters for both ETOPO and its matched parent")
    parser.add_argument("--refiner-path", type=Path, help="Override the critic interpolation refiner at z1–z10")
    parser.add_argument("--patch-mean-pdf-path", type=Path)
    parser.add_argument("--analysis-dir", type=Path, default=defaults.analysis_dir,
                        help="Stats root containing zN/calibration.json")
    parser.add_argument("--model-layer-specs", default=defaults.model_layer_specs)
    for name in ("generator_hyperplane_loss_weight", "critic_center_loss_weight", "critic_l1_loss_weight"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--critic-interpolation-loss-weight", type=float,
                        help=f"Defaults to {DEFAULT_MEASURED_INTERPOLATION_LOSS_WEIGHT} for measured references "
                             "at z11–z20 and zero otherwise")
    parser.add_argument("--augment-real-patches", action=argparse.BooleanOptionalAction, default=defaults.augment_real_patches)
    args = parser.parse_args(argv)

    try:
        config = ZnUpscalerConfig(
            device=args.device,
            num_steps=args.num_steps,
            input_maps_per_batch=args.input_maps_per_batch,
            patches_per_batch=args.patches_per_batch,
            input_map_loading_workers=args.input_map_loading_workers,
            input_map_generation_batch_size=args.input_map_generation_batch_size,
            z_level=args.z_level,
            augment_real_patches=args.augment_real_patches,
            base_dir=args.base_dir,
            fabdem_base_dir=args.fabdem_base_dir,
            use_fabdem_references=args.fabdem_references,
            reference_mean_tolerance_m=args.reference_mean_tolerance_m,
            reference_match_temperature_m=args.reference_match_temperature_m,
            fabdem_min_mean_m=args.fabdem_min_mean_m,
            etopo_max_mean_m=args.etopo_max_mean_m,
            refiner_path=args.refiner_path,
            patch_mean_pdf_path=args.patch_mean_pdf_path,
            analysis_dir=args.analysis_dir,
            model_layer_specs=args.model_layer_specs,
            generator_hyperplane_loss_weight=args.generator_hyperplane_loss_weight,
            critic_center_loss_weight=args.critic_center_loss_weight,
            critic_l1_loss_weight=args.critic_l1_loss_weight,
            critic_interpolation_loss_weight=args.critic_interpolation_loss_weight,
            critic_extreme_patch_count=args.critic_extreme_patch_count,
            minimum_steps=args.minimum_steps,
            loss_lookback_steps=args.loss_lookback_steps,
            profile=args.profile,
            profile_wait_steps=args.profile_wait_steps,
            profile_warmup_steps=args.profile_warmup_steps,
            profile_active_steps=args.profile_active_steps,
            profile_shapes=args.profile_shapes,
            profile_memory=args.profile_memory,
            profile_stacks=args.profile_stacks,
            profile_only=args.profile_only,
        )
    except ValueError as error:
        parser.error(str(error))
    if torch.device(config.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("Upscaler training requires CUDA; inference and map generation also support CPU")
    train_zn_map_upscaler(config)


if __name__ == "__main__":
    main()
