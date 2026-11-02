import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
from terrain_higan.projects.z0_generator.export import export_z0_generator
from terrain_higan.projects.z0_generator.models import Z0Generator
from terrain_higan.models.patch_critic import PatchCritic, CRITIC_LAYER_SPECS_BY_PATCH_SIZE
from terrain_higan.etopo.sampling import PatchMeanSampler
from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes
from terrain_higan.projects.z0_generator.stages import (
    GANTrainStage, GenerateReferencePatchesStage, TensorBoardLogStage, Z0GeneratorStepData,
    Z0GeneratorLossTrendStage,
)
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.generate_input_maps import generate_maps
from terrain_higan.tensorboard_utils.tensorboard_helpers import VALID_RUN_MARKER_FILE
from terrain_higan.training import TrainingLoop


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
        config, patch_generator_path=config.patch_generator_path.resolve(strict=True),
        patch_mean_pdf_path=config.patch_mean_pdf_path.resolve(strict=True),
        hyperplanes_path=config.hyperplanes_path.resolve(strict=True),
    )
    probes = PatchHyperplanes.load(config.hyperplanes_path, z_level=0, patch_size=3).to(device)
    pdf = torch.load(config.patch_mean_pdf_path, weights_only=True, map_location=device)
    sampler = PatchMeanSampler(pdf)
    reference_generator = load_patch_generator(config.patch_generator_path, device=device, expected_z_level=0)
    if reference_generator.patch_size != config.patch_size:
        raise ValueError("Reference patch generator must produce 3x3 patches")
    if not torch.allclose(reference_generator.patch_deviation_divisor, probes.patch_deviation_divisor):
        raise ValueError("Reference patch generator and hyperplanes use different deviation divisors")
    generator = Z0Generator(output_clip_range=config.generator_output_clip_range).to(device)
    discriminator = PatchCritic(CRITIC_LAYER_SPECS_BY_PATCH_SIZE[3]).to(device)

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
    torch.save(torch.load(config.hyperplanes_path, weights_only=True, map_location="cpu"),
               config.model_run_dir / "patch_hyperplanes.pt")
    (config.model_run_dir / "training_config.json").write_text(json.dumps(asdict(config), default=str, indent=2) + "\n")
    writer = SummaryWriter(config.run_dir)

    (config.run_dir / VALID_RUN_MARKER_FILE).touch()
    try:
        loss_trend = Z0GeneratorLossTrendStage(
            config.loss_lookback_steps, minimum_steps=config.minimum_steps,
            elevation_min_improvement_percent=config.elevation_min_improvement_percent,
        )
        stages = [
            GenerateReferencePatchesStage(reference_generator, sampler, config.patches_per_batch),
            GANTrainStage(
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
                generator_hyperplane_loss_weight=config.generator_hyperplane_loss_weight,
                critic_center_loss_weight=config.critic_center_loss_weight,
                critic_l1_loss_weight=config.critic_l1_loss_weight,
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
        (config.model_run_dir / "training_state.json").write_text(json.dumps({
            "steps": loop.context.step_number,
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
        file_batch_size=input_map_config.input_maps_per_batch,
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
    for name in ("patch_generator_path", "patch_mean_pdf_path", "hyperplanes_path"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    parser.add_argument("--seed", type=int, default=defaults.seed)
    for name in ("generator_adversarial_loss_weight", "generator_elevation_loss_weight",
                 "generator_hyperplane_loss_weight", "critic_center_loss_weight", "critic_l1_loss_weight"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    args = parser.parse_args(argv)
    train_z0_generator(config=Z0GeneratorConfig(**vars(args)))


if __name__ == "__main__":
    main()
