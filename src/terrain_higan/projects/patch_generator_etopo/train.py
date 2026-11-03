"""Run one level's elevation-conditioned patch training on CUDA.

This entry point connects the shared shard loader to this project's models and
training stages, loads the existing analysis calibration, and saves the trained
generator in checkpoint, PT2, and ONNX formats. Invoke with python -m and --z-level.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.export import export_patch_generator
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic, PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import (
    LogStage, PatchGeneratorLossTrendStage, PatchGeneratorStepData, SelectPatchesStage, TrainStage,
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
    probes = PatchHyperplanes.load(config.hyperplanes_path, z_level=config.z_level, patch_size=config.patch_size)
    pdf = torch.load(config.patch_mean_pdf_path, weights_only=True, map_location=device)
    if pdf.ndim != 2 or pdf.shape[0] != 2 or pdf.shape[1] < 2 or not torch.isfinite(pdf).all().item():
        raise ValueError("Invalid patch-mean PDF artifact")
    if not (pdf[0, 1:] > pdf[0, :-1]).all().item() or (pdf[1] < 0).any().item():
        raise ValueError("Patch-mean PDF needs increasing grid positions and nonnegative densities")
    generator = PatchGenerator(
        z_level=config.z_level, patch_size=config.patch_size, patch_deviation_divisor=probes.patch_deviation_divisor.item(),
        encoder_layer_specs=config.encoder_layer_specs, generator_layer_specs=config.generator_layer_specs,
        normalized_clip=config.normalized_clip,
    ).to(device)
    critic = PatchCritic(config.critic_layer_specs).to(device)
    probes = probes.to(device)
    # Fail on unsupported exports before starting a long training run.
    with TemporaryDirectory() as directory:
        export_patch_generator(generator, Path(directory), z_level=config.z_level)
    config.model_run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(asdict(config), default=str, indent=2) + "\n")
    # Preserve the exact training calibration with the model artifacts.
    torch.save(torch.load(config.hyperplanes_path, map_location="cpu", weights_only=True),
               config.model_run_dir / "patch_hyperplanes.pt")
    torch.save(pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=config.learning_rate, betas=(0.0, 0.9))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(0.0, 0.9))
    writer = SummaryWriter(str(config.run_dir))
    try:
        loader = PatchLoaderStage(
            z_level=config.dataset_z_level, patch_size=config.patch_size,
            patches_per_batch=config.candidates_per_batch, target_attr="candidate_patches",
            base_dir=config.base_dir, device=device,
        )
        loss_trend = PatchGeneratorLossTrendStage(
            config.loss_lookback_steps, minimum_steps=config.minimum_steps,
        )
        stages = [
            loader, SelectPatchesStage(config, pdf),
            TrainStage(generator, critic, probes, generator_optimizer, critic_optimizer,
                       config.hyperplane_loss_weight, config.drift_loss_weight, config.critic_center_loss_weight,
                       config.critic_l1_loss_weight),
            LogStage(config, generator, writer, pdf),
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
        writer.close()


def main(argv: list[str] | None = None) -> None:
    defaults = PatchGeneratorConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z-level", type=int, default=defaults.z_level)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--encoder-layer-specs", default=None,
                        help="Context encoder c/k/s/d specs; defaults depend on the selected patch size")
    parser.add_argument("--generator-layer-specs", default=defaults.generator_layer_specs,
                        help="Local generator c/k/s/d specs: two 3x3 layers followed by a 1x1 tail")
    for name in ("candidates_per_batch", "patches_per_batch",
                 "num_steps", "minimum_steps", "loss_lookback_steps", "log_every_steps", "image_every_steps", "preview_elevation_count",
                 "checkpoint_every_steps", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("learning_rate", "hyperplane_loss_weight", "drift_loss_weight", "critic_center_loss_weight",
                 "critic_l1_loss_weight", "normalized_clip",
                 "inverse_pdf_weight_central_fraction", "inverse_pdf_weight_cap_stddevs"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--critic-layer-specs", default=None,
                        help="Critic channels/kernel specs; defaults depend on the selected patch size")
    for name in ("base_dir", "analysis_dir", "model_dir", "run_root"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    train_patch_generator(PatchGeneratorConfig(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
