import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file
import torch
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.models.patch_critic import CRITIC_PATCH_CHANNELS, CriticPatchFeatures, PatchCritic
from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
from terrain_higan.projects.z0_generator.export import export_z0_generator
from terrain_higan.projects.z0_generator.models import Z0Generator
from terrain_higan.projects.z0_generator.config import CRITIC_LAYER_SPECS
from terrain_higan.etopo.patch_mean_pdf import load_patch_mean_pdf
from terrain_higan.etopo.dataloader import _discover_shards, iter_raw_patch_batches
from terrain_higan.training.patch_calibration import CARDINAL_SAMPLE_SIZE, fit_critic_difference_asinh_divisor
from terrain_higan.training.checkpoints import BestWeightsCheckpoint
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.real_patches import SelectRealPatchesStage
from terrain_higan.training.patch_hyperplanes import StandardizedHyperplanes
from terrain_higan.projects.z0_generator.stages import (
    GANTrainStage, TensorBoardLogStage, Z0GeneratorStepData,
    Z0GeneratorLossTrendStage,
)
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.generate_input_maps import generate_maps
from terrain_higan.tensorboard_utils.tensorboard_helpers import VALID_RUN_MARKER_FILE
from terrain_higan.training import TrainingLoop


def _fit_critic_difference_divisor(config: Z0GeneratorConfig, device: torch.device) -> float:
    shards = _discover_shards(config.base_dir, config.z_level, config.patch_size)
    samples = []
    remaining = CARDINAL_SAMPLE_SIZE
    for patches in iter_raw_patch_batches(shards, config.patch_size, CARDINAL_SAMPLE_SIZE):
        samples.append(patches[:remaining])
        remaining -= len(samples[-1])
        if not remaining:
            break
    if not samples:
        raise ValueError("No z0 patches found for critic calibration")
    patches = torch.cat(samples).to(device=device, dtype=torch.float64)
    return fit_critic_difference_asinh_divisor(patches, load_elevation_normalization().std_m)


def train_z0_generator(
    input_map_config: ZnUpscalerConfig | None = None,
    *,
    config: Z0GeneratorConfig | None = None,
) -> None:
    config = config or Z0GeneratorConfig()
    device = torch.device(config.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Z0 training requires CUDA; inference and preprocessing also support CPU")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if input_map_config is None:
        input_map_config = ZnUpscalerConfig(z_level=1)
    torch.cuda.set_device(device)
    torch.manual_seed(config.seed)
    config = replace(
        config, base_dir=config.base_dir.resolve(strict=True),
        patch_mean_pdf_path=config.patch_mean_pdf_path.resolve(strict=True),
    )
    critic_divisor = _fit_critic_difference_divisor(config, device)
    patch_features = CriticPatchFeatures(critic_divisor).to(device)
    probes = StandardizedHyperplanes(patch_size=config.patch_size, channels=CRITIC_PATCH_CHANNELS).to(device)
    pdf = load_patch_mean_pdf(config.patch_mean_pdf_path, device=device)
    generator = Z0Generator().to(device)
    discriminator = PatchCritic(CRITIC_LAYER_SPECS).to(device)

    _probe_generator_export(generator, config)

    generator_optimizer = torch.optim.AdamW(
        generator.parameters(),
        lr=config.generator_learning_rate,
        betas=config.generator_adam_betas,
    )
    discriminator_optimizer = torch.optim.AdamW(
        discriminator.parameters(),
        lr=config.discriminator_learning_rate,
        betas=config.discriminator_adam_betas,
    )

    config.model_run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    training_config = dict(asdict(config), critic_difference_asinh_divisor=critic_divisor)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(training_config, default=str, indent=2) + "\n")
    writer = SummaryWriter(config.run_dir)

    (config.run_dir / VALID_RUN_MARKER_FILE).touch()
    try:
        checkpoint_path = config.model_run_dir / "best_generator.safetensors"

        def save_checkpoint(step: int, score: float) -> None:
            temporary = checkpoint_path.with_suffix(".tmp")
            save_file(
                {name: value.detach().cpu().contiguous() for name, value in generator.state_dict().items()},
                temporary, metadata={"step": str(step), "elevation_loss": str(score)},
            )
            temporary.replace(checkpoint_path)

        checkpoint = BestWeightsCheckpoint(
            save_checkpoint, path=checkpoint_path, start_step=30_000, metric="elevation_loss",
        )
        loss_trend = Z0GeneratorLossTrendStage(
            config.loss_lookback_steps, minimum_steps=config.minimum_steps,
            elevation_min_improvement_percent=config.elevation_min_improvement_percent,
        )
        stages = [
            PatchLoaderStage(
                z_level=config.z_level, patch_size=config.patch_size,
                patches_per_batch=config.real_candidates_per_batch, target_attr="candidate_patches",
                base_dir=config.base_dir, device=device,
            ),
            SelectRealPatchesStage(
                augment_real_patches=config.augment_real_patches,
                patch_mean_pdf=pdf, patches_per_batch=config.patches_per_batch,
                central_fraction=config.inverse_pdf_weight_central_fraction,
                cap_stddevs=config.inverse_pdf_weight_cap_stddevs,
            ),
            GANTrainStage(
                checkpoint=checkpoint,
                generator=generator,
                discriminator=discriminator,
                generator_optimizer=generator_optimizer,
                discriminator_optimizer=discriminator_optimizer,
                noise_size=config.noise_size,
                patch_size=config.patch_size,
                generated_images_per_batch=config.generated_images_per_batch,
                generator_adversarial_loss_weight=config.generator_adversarial_loss_weight,
                generator_elevation_loss_weight=config.generator_elevation_loss_weight,
                probes=probes,
                patch_features=patch_features,
                generator_hyperplane_loss_weight=config.generator_hyperplane_loss_weight,
                critic_center_loss_weight=config.critic_center_loss_weight,
                critic_l1_loss_weight=config.critic_l1_loss_weight,
                critic_interpolation_loss_weight=config.critic_interpolation_loss_weight,
                device=device,
            ),
            TensorBoardLogStage(
                writer=writer,
                patch_size=config.patch_size,
                log_every_steps=config.log_every_steps,
                image_every_steps=config.image_every_steps,
            ),
            loss_trend,
        ]
        loop = TrainingLoop(
            stages=stages,
            step_data_factory=Z0GeneratorStepData,
            num_steps=config.num_steps,
        )
        loop.run(should_continue=loss_trend.should_continue)
        export_step, export_score = loop.context.step_number, None
        if checkpoint.selected_checkpoint is not None:
            export_step, export_score = checkpoint.selected_checkpoint
            generator.load_state_dict(load_file(checkpoint_path))
        (config.model_run_dir / "training_state.json").write_text(json.dumps({
            "steps": loop.context.step_number,
            "export_step": export_step,
            "export_elevation_loss": export_score,
            "stopped_early": loop.context.step_number < config.num_steps,
        }, indent=2) + "\n")
        state_dict_path, pt2_path, onnx_path, metadata_path = export_z0_generator(generator, config)
        print(f"Exported z0 generator state dict: {state_dict_path}")
        print(f"Exported z0 generator PT2: {pt2_path}")
        print(f"Exported z0 generator ONNX: {onnx_path}")
        print(f"Exported z0 generator metadata: {metadata_path}")
        materialize_trained_z0_maps(config, input_map_config, device)
    finally:
        writer.close()


def _probe_generator_export(generator: Z0Generator, config: Z0GeneratorConfig) -> None:
    with TemporaryDirectory() as temporary_dir:
        probe_paths = export_z0_generator(
            generator,
            config,
            output_dir=Path(temporary_dir),
            update_latest=False,
        )
        for probe_path in probe_paths:
            if not probe_path.is_file() or probe_path.stat().st_size == 0:
                raise RuntimeError(f"Z0 generator export probe did not write {probe_path}")


def materialize_trained_z0_maps(
        config: Z0GeneratorConfig,
        input_map_config: ZnUpscalerConfig,
        device: torch.device,
) -> None:
    output_dir = input_map_config.maps_dir / "z0"
    generated_sample_count = generate_maps(
        z_level=0,
        level_name="z0",
        total_samples=input_map_config.input_map_total_samples,
        batch_size=input_map_config.input_map_generation_batch_size,
        file_batch_size=input_map_config.input_map_file_batch_size,
        map_size=input_map_config.input_map_size,
        mode="rebuild",
        output_dir=output_dir,
        source_dir=None,
        model_dir=input_map_config.model_dir,
        z0_model_path=config.pt2_path,
        device=device,
        progress=True,
    )
    print(f"Materialized {generated_sample_count:,} z0 maps in {output_dir}")


def main(argv: list[str] | None = None) -> None:
    defaults = Z0GeneratorConfig()
    parser = argparse.ArgumentParser(description="Train the z0 generator (requires CUDA)")
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--generated-size", type=int, default=defaults.generated_size)
    parser.add_argument("--generated-images-per-batch", type=int, default=defaults.generated_images_per_batch)
    parser.add_argument("--patches-per-batch", type=int, default=defaults.patches_per_batch)
    parser.add_argument("--num-steps", type=int, default=defaults.num_steps)
    parser.add_argument("--minimum-steps", type=int, default=defaults.minimum_steps)
    parser.add_argument("--loss-lookback-steps", type=int, default=defaults.loss_lookback_steps)
    parser.add_argument("--elevation-min-improvement-percent", type=float, default=defaults.elevation_min_improvement_percent)
    parser.add_argument("--real-candidates-per-batch", type=int, default=defaults.real_candidates_per_batch)
    for name in ("base_dir", "patch_mean_pdf_path"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    parser.add_argument("--seed", type=int, default=defaults.seed)
    for name in ("generator_adversarial_loss_weight", "generator_elevation_loss_weight",
                 "generator_hyperplane_loss_weight", "critic_center_loss_weight", "critic_l1_loss_weight",
                 "critic_interpolation_loss_weight",
                 "inverse_pdf_weight_central_fraction", "inverse_pdf_weight_cap_stddevs"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--augment-real-patches", action=argparse.BooleanOptionalAction, default=defaults.augment_real_patches)
    args = parser.parse_args(argv)
    train_z0_generator(config=Z0GeneratorConfig(**vars(args)))


if __name__ == "__main__":
    main()
