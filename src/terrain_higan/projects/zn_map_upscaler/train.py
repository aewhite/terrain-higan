import argparse
import gc
import json
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.etopo.analyze_patches import load_patch_mean_pdf
from terrain_higan.etopo.dataloader import _discover_shards
from terrain_higan.projects.zn_map_upscaler.analyze_input_maps import analyze_input_maps
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.generate_input_maps import generate_maps
from terrain_higan.projects.zn_map_upscaler.models import ZnPatchCritic, ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.reference_patches import load_reference_refiner
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.generated_patches import GenerateReferencePatchesStage, load_reference_generator
from terrain_higan.training.real_patches import SelectRealPatchesStage
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.zn_map_upscaler.profiling import (
    ProfiledStage,
    run_training_loop,
    validate_profile_device,
)
from terrain_higan.projects.zn_map_upscaler.save import (
    load_zn_map_upscaler, restore_upscaler_scalars, save_upscaler_scalars,
    save_zn_map_upscaler, upscaler_scalar_parameters,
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
from terrain_higan.training import TrainingLoop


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
    probes = RandomHyperplanes(patch_size=config.patch_size).to(device)
    reference_config = {}
    patch_mean_pdf = None
    if config.z_level > 10:
        checkpoint_path = config.refiner_path.resolve(strict=True)
        refiner = load_reference_refiner(checkpoint_path, device=device)
        reference_config.update(reference_source="stochastic_patch_refiner", refiner_path=checkpoint_path,
                                reference_training_z_level=10, refiner_format_version=refiner.format_version)
    elif config.reference_source == "frozen":
        checkpoint_path = config.patch_generator_path.resolve(strict=True)
        reference_generator = load_reference_generator(
            checkpoint_path, z_level=config.z_level, patch_size=config.patch_size,
            probes=probes, device=device,
        )
        reference_config["patch_generator_path"] = checkpoint_path
    else:
        base_dir = config.base_dir.resolve(strict=True)
        pdf_path = config.patch_mean_pdf_path.resolve(strict=True)
        _discover_shards(base_dir, config.dataset_z_level, config.patch_size)
        patch_mean_pdf = load_patch_mean_pdf(pdf_path, device=device)
        reference_config.update(base_dir=base_dir, patch_mean_pdf_path=pdf_path)
    analyze_training_input_maps(config, device)
    input_map_patch_mean_pdf = load_patch_mean_pdf(
        config.input_map_patch_mean_pdf_path,
        device=device,
    )
    model = ZnUpscalerModel(layer_specs=config.model_layer_specs).to(device)
    scalar_source = restore_upscaler_scalars(model, config)
    if scalar_source is not None:
        print(f"Restored upscaler scalars from {scalar_source}")
    critic = ZnPatchCritic(config.critic_layer_specs).to(device)
    _probe_model_save(model, config)
    scalars = tuple(upscaler_scalar_parameters(model).values())
    scalar_ids = {id(parameter) for parameter in scalars}
    model_optimizer = torch.optim.AdamW(
        [
            {"params": [parameter for parameter in model.parameters() if id(parameter) not in scalar_ids]},
            # A flat batch gives log_pixel_step zero gradient, so keep this group free of momentum and decay.
            {"params": scalars, "lr": config.scalar_learning_rate,
             "betas": (0.0, config.adam_betas[1]), "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=config.adam_betas,
    )
    critic_optimizer = torch.optim.AdamW(
        [
            {"params": chain(critic.first_layer.parameters(), critic.network.parameters())},
            {"params": critic.input_normalization.parameters(),
             "lr": config.scalar_learning_rate, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=config.adam_betas,
    )
    if not config.profile_only:
        config.model_run_dir.mkdir(parents=True, exist_ok=True)
        training_config = asdict(config)
        training_config.update(reference_config)
        (config.model_run_dir / "training_config.json").write_text(json.dumps(training_config, default=str, indent=2) + "\n")
        if patch_mean_pdf is not None:
            torch.save(patch_mean_pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    writer = SummaryWriter(config.run_dir)

    (config.run_dir / VALID_RUN_MARKER_FILE).touch()
    input_map_stage = None
    try:
        loss_trend = ZnUpscalerLossTrendStage(
            config.loss_lookback_steps, minimum_steps=config.minimum_steps,
        )
        input_map_stage = MaterializedInputMapStage(
            maps_dir=config.maps_dir,
            z_level=config.z_level,
            source_level_name=config.predecessor_level_name,
            maps_per_batch=config.input_maps_per_batch,
            loading_workers=config.input_map_loading_workers,
            metric_patch_size=config.input_metric_patch_size,
            input_map_patch_mean_pdf=input_map_patch_mean_pdf,
            selected_patch_count=config.patches_per_batch,
            inverse_pdf_weight_central_fraction=config.inverse_pdf_weight_central_fraction,
            inverse_pdf_weight_cap_stddevs=config.inverse_pdf_weight_cap_stddevs,
            device=device,
        )
        stages = [input_map_stage]
        if config.z_level > 10:
            stages.append(RefineReferencePatchesStage(refiner))
        elif config.reference_source == "frozen":
            stages.append(GenerateReferencePatchesStage(
                reference_generator, patches_per_batch=config.patches_per_batch,
            ))
        else:
            stages.extend([
                PatchLoaderStage(
                    z_level=config.dataset_z_level, patch_size=config.patch_size,
                    patches_per_batch=config.input_maps_per_batch, target_attr="candidate_patches",
                    base_dir=base_dir, device=device,
                ),
                SelectRealPatchesStage(
                    z_level=config.z_level, patch_mean_pdf=patch_mean_pdf, patches_per_batch=config.patches_per_batch,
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
                raw_moments_loss_weight=config.raw_moments_loss_weight,
                real_normalization_loss_weight=config.real_normalization_loss_weight,
                parent_mean_loss_weight=config.generator_parent_mean_loss_weight,
            ),
            loss_trend,
            ZnUpscalerTensorBoardStage(
                writer,
                model=model,
                critic=critic,
                scalar_cache_path=None if config.profile_only else config.scalar_cache_path,
                log_every_steps=config.log_every_steps,
                image_every_steps=config.image_every_steps,
                critic_extreme_patch_count=config.critic_extreme_patch_count,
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
        (config.model_run_dir / "training_state.json").write_text(json.dumps({
            "steps": loop.context.step_number, "stopped_early": loop.context.step_number < config.num_steps,
        }, indent=2) + "\n")
        save_upscaler_scalars(model, config.scalar_cache_path)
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
    parser.add_argument("--num-steps", type=int, default=defaults.num_steps)
    parser.add_argument(
        "--input-maps-per-batch", type=int, default=defaults.input_maps_per_batch,
        help="Candidate count for predecessor maps and real ETOPO patches",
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
    parser.add_argument("--z-level", type=int, default=defaults.z_level)
    parser.add_argument(
        "--critic-extreme-patch-count", type=int, default=16,
        help="Patches per highest/lowest real/fake critic-score image grid",
    )
    parser.add_argument(
        "--minimum-steps", type=int, default=defaults.minimum_steps,
        help="Minimum training steps before loss trends can stop training",
    )
    parser.add_argument(
        "--loss-lookback-steps", type=int, default=10_000,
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
    parser.add_argument("--reference-source", choices=("frozen", "real"), default=defaults.reference_source,
                        help="Reference source for z1-z10; z11+ use the scale-invariant upscaler")
    parser.add_argument("--patch-generator-path", type=Path)
    parser.add_argument("--refiner-path", type=Path,
                        help="Frozen z10 stochastic patch refiner checkpoint for z11+")
    parser.add_argument("--patch-mean-pdf-path", type=Path)
    parser.add_argument("--model-layer-specs", default=defaults.model_layer_specs)
    for name in ("generator_hyperplane_loss_weight", "critic_center_loss_weight", "critic_l1_loss_weight"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    args = parser.parse_args(argv)

    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("Upscaler training requires CUDA; inference and map generation also support CPU")
    train_zn_map_upscaler(
        ZnUpscalerConfig(
            device=args.device,
            num_steps=args.num_steps,
            input_maps_per_batch=args.input_maps_per_batch,
            patches_per_batch=args.patches_per_batch,
            input_map_loading_workers=args.input_map_loading_workers,
            input_map_generation_batch_size=args.input_map_generation_batch_size,
            z_level=args.z_level,
            base_dir=args.base_dir,
            reference_source=args.reference_source,
            patch_generator_path=args.patch_generator_path,
            refiner_path=args.refiner_path,
            patch_mean_pdf_path=args.patch_mean_pdf_path,
            model_layer_specs=args.model_layer_specs,
            generator_hyperplane_loss_weight=args.generator_hyperplane_loss_weight,
            critic_center_loss_weight=args.critic_center_loss_weight,
            critic_l1_loss_weight=args.critic_l1_loss_weight,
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
    )


if __name__ == "__main__":
    main()
