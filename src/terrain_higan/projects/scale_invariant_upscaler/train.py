"""Train the shared 5x5 -> 10x10 upscaler on equal samples from z8–z10 by default."""
import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.sampling import PatchMeanSampler
from terrain_higan.projects.scale_invariant_upscaler.config import ScaleInvariantUpscalerConfig, SUPPORTED_Z_LEVELS
from terrain_higan.projects.scale_invariant_upscaler.models import ScaleInvariantUpscaler, PatchCritic
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.scale_invariant_upscaler.export import export_generator, save_generator_checkpoint
from terrain_higan.projects.scale_invariant_upscaler.stages import StepData, SelectPatchesStage, TrainStage, LogStage
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.training_loop import TrainingLoop
from terrain_higan.training.loss_trend import LossTrendStage


def train_scale_invariant_upscaler(config: ScaleInvariantUpscalerConfig) -> dict[str, Path]:
    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(config.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Training requires an available, explicitly selected CUDA device")
    torch.cuda.set_device(device)
    torch.manual_seed(config.seed)
    normalization = asdict(load_elevation_normalization())
    pdfs = {}
    for z in config.z_levels:
        pdfs[z] = torch.load(config.analysis_dir / f"z{z}" / "patch_mean_pdf.pt", weights_only=True, map_location=device)
        PatchMeanSampler(pdfs[z])  # Validate uniform grid and positive finite density mass.
    generator = ScaleInvariantUpscaler(z_level=config.z_level).to(device)
    critic, probes = PatchCritic().to(device), RandomHyperplanes(patch_size=10).to(device)
    # Detect export failures before committing to a long training run.
    with TemporaryDirectory() as directory:
        export_generator(generator, Path(directory), normalization=normalization, training_z_levels=config.z_levels)
    config.model_run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(asdict(config), default=str, indent=2) + "\n")
    torch.save({z: pdf.cpu() for z, pdf in pdfs.items()}, config.model_run_dir / "patch_mean_pdfs.pt")
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=config.learning_rate, betas=(0.0, 0.9))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(0.0, 0.9))
    writer = SummaryWriter(str(config.run_dir))
    loaders = []
    try:
        for z in config.z_levels:
            loaders.append(PatchLoaderStage(z_level=z, patch_size=10, patches_per_batch=config.candidates_per_level,
                                            target_attr=f"candidate_z{z}", base_dir=config.base_dir, device=device))
        trend = LossTrendStage(config.loss_lookback_steps, minimum_steps=config.minimum_steps,
                              maximize=("critic_loss",), minimize=("generator_adversarial_loss", "hyperplane_loss"))
        stages = [*loaders, SelectPatchesStage(config, pdfs),
                  TrainStage(generator, critic, probes, generator_optimizer, critic_optimizer, config),
                  LogStage(config, generator, writer, normalization), trend]
        loop = TrainingLoop(stages, StepData, config.num_steps)
        loop.run(should_continue=trend.should_continue)
        save_generator_checkpoint(generator, config.model_run_dir / "generator.pt",
                                  normalization=normalization, training_z_levels=config.z_levels)
        torch.save(dict(critic_type="paired_residual", critic=critic.state_dict(), generator_optimizer=generator_optimizer.state_dict(),
                        critic_optimizer=critic_optimizer.state_dict(), steps=loop.context.step_number),
                   config.model_run_dir / "training_state.pt")
        paths = export_generator(generator, config.model_run_dir, normalization=normalization, training_z_levels=config.z_levels)
        latest = config.model_dir / "latest"
        temporary_latest = config.model_dir / ".latest.tmp"
        temporary_latest.unlink(missing_ok=True)
        temporary_latest.symlink_to(config.model_run_dir.name, target_is_directory=True)
        temporary_latest.replace(latest)
        print(f"Exported scale-invariant upscaler to {config.model_run_dir}")
        return paths
    finally:
        writer.close()


def main(argv=None):
    defaults = ScaleInvariantUpscalerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    for item in fields(defaults):
        value = getattr(defaults, item.name)
        if item.name == "z_levels":
            parser.add_argument("--z-levels", type=int, nargs="+", choices=SUPPORTED_Z_LEVELS, default=value)
            continue
        argument_type = Path if isinstance(value, Path) else type(value)
        parser.add_argument("--" + item.name.replace("_", "-"), type=argument_type, default=value)
    train_scale_invariant_upscaler(ScaleInvariantUpscalerConfig(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
