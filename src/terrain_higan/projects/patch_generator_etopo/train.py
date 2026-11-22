"""Train elevation-conditioned patch generators on CUDA."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.projects.patch_generator_etopo.config import MAX_ETOPO_Z_LEVEL, MAX_Z_LEVEL, PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.export import export_patch_generator
from terrain_higan.tensorboard_utils import tensorboard_helpers
from terrain_higan.projects.patch_generator_etopo.scalar_parameters import (
    create_generator_optimizer, restore_scalar_parameters, save_scalar_parameters,
)
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic, PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import (
    GenerateReferencePatchesStage, LogStage, PatchGeneratorLossTrendStage, PatchGeneratorStepData,
    SelectPatchesStage, TrainStage,
)
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.training_loop import TrainingLoop


def train_patch_generator(config: PatchGeneratorConfig) -> dict[str, Path]:
    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(config.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Patch generator training requires an available, explicitly selected CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    torch.manual_seed(config.seed)
    probes = RandomHyperplanes(patch_size=config.patch_size)
    reference_stages = []
    pdf = None
    if config.z_level <= MAX_ETOPO_Z_LEVEL:
        pdf = torch.load(config.patch_mean_pdf_path, weights_only=True, map_location=device)
        if pdf.ndim != 2 or pdf.shape[0] != 2 or pdf.shape[1] < 2 or not torch.isfinite(pdf).all().item():
            raise ValueError("Invalid patch-mean PDF artifact")
        if not (pdf[0, 1:] > pdf[0, :-1]).all().item() or (pdf[1] < 0).any().item():
            raise ValueError("Patch-mean PDF needs increasing grid positions and nonnegative densities")
        preview_range = (pdf[0, 0].item(), pdf[0, -1].item())
    else:
        generated_references = GenerateReferencePatchesStage(config, device)
        reference_stages.append(generated_references)
        preview_range = generated_references.target_range
    generator = PatchGenerator(
        z_level=config.z_level, patch_size=config.patch_size,
        encoder_layer_specs=config.encoder_layer_specs, generator_layer_specs=config.generator_layer_specs,
    ).to(device)
    scalar_source = restore_scalar_parameters(generator, config.scalar_cache_path)
    if scalar_source is not None:
        print(f"Restored generator scalars from {scalar_source}")
    critic = PatchCritic(config.critic_layer_specs).to(device)
    probes = probes.to(device)
    # Fail on unsupported exports before starting a long training run.
    with TemporaryDirectory() as directory:
        export_patch_generator(generator, Path(directory), z_level=config.z_level)
    config.model_run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(asdict(config), default=str, indent=2) + "\n")
    if pdf is not None:
        torch.save(pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    generator_optimizer = create_generator_optimizer(
        generator, learning_rate=config.learning_rate, scalar_learning_rate=config.scalar_learning_rate,
    )
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(0.0, 0.9))
    writer = SummaryWriter(str(config.run_dir))
    try:
        if pdf is not None:
            loader = PatchLoaderStage(
                z_level=config.dataset_z_level, patch_size=config.patch_size,
                patches_per_batch=config.candidates_per_batch, target_attr="candidate_patches",
                base_dir=config.base_dir, device=device,
            )
            reference_stages.extend((loader, SelectPatchesStage(config, pdf)))
        loss_trend = PatchGeneratorLossTrendStage(
            config.loss_lookback_steps, minimum_steps=config.minimum_steps,
        )
        stages = [
            *reference_stages,
            TrainStage(generator, critic, probes, generator_optimizer, critic_optimizer,
                       config.hyperplane_loss_weight, config.drift_loss_weight, config.critic_center_loss_weight,
                       config.critic_l1_loss_weight),
            LogStage(config, generator, writer, preview_range),
            loss_trend,
        ]
        loop = TrainingLoop(stages, PatchGeneratorStepData, config.num_steps)
        loop.run(should_continue=loss_trend.should_continue)
        paths = export_patch_generator(generator, config.model_run_dir, z_level=config.z_level)
        torch.save({"critic": critic.state_dict(), "generator_optimizer": generator_optimizer.state_dict(),
                    "critic_optimizer": critic_optimizer.state_dict(), "steps": loop.context.step_number},
                   config.model_run_dir / "training_state.pt")
        latest = config.model_run_dir.parent / "latest"
        temporary_latest = latest.with_name(".latest.tmp")
        temporary_latest.symlink_to(config.model_run_dir.name, target_is_directory=True)
        temporary_latest.replace(latest)
        print(f"Exported patch generator artifacts to {config.model_run_dir}")
        return paths
    finally:
        try:
            save_scalar_parameters(generator, config.scalar_cache_path)
        finally:
            writer.close()


def main(argv: list[str] | None = None) -> None:
    defaults = PatchGeneratorConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--z-level", type=int, help=f"Train one level. Default: z{MAX_ETOPO_Z_LEVEL + 1} through z{MAX_Z_LEVEL}.",
    )
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--predecessor-path", type=Path, help="Override the predecessor for the first level trained.")
    parser.add_argument("--refiner-path", type=Path, default=defaults.refiner_path)
    parser.add_argument("--num-steps", type=int, default=defaults.num_steps)
    parser.add_argument("--minimum-steps", type=int, default=defaults.minimum_steps)
    parser.add_argument("--loss-lookback-steps", type=int, default=defaults.loss_lookback_steps)
    options = vars(parser.parse_args(argv))
    z_level = options.pop("z_level")
    predecessor_path = options.pop("predecessor_path")
    levels = range(MAX_ETOPO_Z_LEVEL + 1, MAX_Z_LEVEL + 1) if z_level is None else (z_level,)
    configs = [
        PatchGeneratorConfig(z_level=level, predecessor_path=predecessor_path if index == 0 else None, **options)
        for index, level in enumerate(levels)
    ]
    tensorboard_helpers.start_tensorboard_detached()
    for config in configs:
        train_patch_generator(config)


if __name__ == "__main__":
    main()
