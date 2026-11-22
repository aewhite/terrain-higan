"""Train the independent stochastic 5x5 -> 10x10 refiner on real z10 terrain."""
import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.sampling import PatchMeanSampler
from terrain_higan.projects.stochastic_patch_refiner.config import PatchRefinerConfig
from terrain_higan.projects.stochastic_patch_refiner.data import SAMPLING_POLICY, SelectPatchesStage
from terrain_higan.projects.stochastic_patch_refiner.export import export_generator
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner, PatchCritic
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.stochastic_patch_refiner.stages import StepData, TrainStage, LogStage, CheckpointStage
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.response_scalars import (
    create_generator_optimizer, restore_scalar_parameters, save_scalar_parameters,
)
from terrain_higan.training.training_loop import TrainingLoop


def train_patch_refiner(config):
    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(config.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Training requires an available explicitly selected CUDA device, e.g. cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(config.seed)
    normalization = asdict(load_elevation_normalization())
    pdf = torch.load(config.analysis_dir / "z10" / "patch_mean_pdf.pt", weights_only=True, map_location=device)
    PatchMeanSampler(pdf)
    generator = PatchRefiner().to(device)
    scalar_source = restore_scalar_parameters(generator, config.scalar_cache_path)
    if scalar_source is not None:
        print(f"Restored refiner scalars from {scalar_source}")
    critic = PatchCritic().to(device)
    probes = RandomHyperplanes(patch_size=10).to(device)
    # Find export/interface problems before spending a training budget.
    with TemporaryDirectory() as directory:
        export_generator(generator, directory, normalization=normalization)
    config.model_run_dir.mkdir(parents=True, exist_ok=False)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    document = dict(config=asdict(config), sampling_policy=SAMPLING_POLICY,
                    patch_normalization="asinh(2 * (patch - mean) / std) with independent patch statistics",
                    elevation_normalization=normalization)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(document, default=str, indent=2) + "\n")
    torch.save(pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    gopt = create_generator_optimizer(
        generator, learning_rate=config.learning_rate, scalar_learning_rate=config.scalar_learning_rate,
    )
    copt = torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(0., 0.9))
    writer = SummaryWriter(str(config.run_dir))
    try:
        loader = PatchLoaderStage(z_level=10, patch_size=10, patches_per_batch=config.candidates_per_batch,
                                  target_attr="candidate_patches", base_dir=config.base_dir, device=device)
        stages = [loader, SelectPatchesStage(config, pdf), TrainStage(generator, critic, probes, gopt, copt, config),
                  LogStage(config, generator, writer, normalization),
                  CheckpointStage(config, generator, critic, gopt, copt, normalization)]
        TrainingLoop(stages, StepData, config.num_steps).run()
        # Periodic/final eager weights are durable even if PT2 validation fails.
        paths = export_generator(generator, config.model_run_dir, normalization=normalization)
        temporary_latest = config.model_dir / ".latest.tmp"
        temporary_latest.unlink(missing_ok=True)
        temporary_latest.symlink_to(config.run_name, target_is_directory=True)
        temporary_latest.replace(config.model_dir / "latest")
        print(f"Exported stochastic patch refiner to {config.model_run_dir}")
        return paths
    finally:
        try:
            save_scalar_parameters(generator, config.scalar_cache_path)
        finally:
            writer.close()


def main(argv=None):
    defaults = PatchRefinerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    for item in fields(defaults):
        value = getattr(defaults, item.name)
        parser.add_argument("--" + item.name.replace("_", "-"),
                            type=Path if isinstance(value, Path) else type(value), default=value)
    return train_patch_refiner(PatchRefinerConfig(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
