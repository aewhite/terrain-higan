"""Train a stochastic patch refiner on real ETOPO terrain at z1 through z10."""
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
from terrain_higan.training.latest import update_latest_symlink
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.patch_calibration import generate_patch_calibration, load_patch_calibration
from terrain_higan.training.training_loop import TrainingLoop


def train_patch_refiner(config):
    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(config.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Training requires an available explicitly selected CUDA device, e.g. cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(config.seed)
    normalization = asdict(load_elevation_normalization())
    try:
        calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
    except FileNotFoundError:
        print(f"Generating patch calibration for z{config.z_level}", flush=True)
        generate_patch_calibration(
            config.z_level, base_dir=config.base_dir, stats_dir=config.analysis_dir, device=device,
        )
        calibration = load_patch_calibration(config.z_level, stats_dir=config.analysis_dir)
    residual_fit = calibration.asinh.si_residual
    if calibration.patch_size != config.patch_size or residual_fit is None:
        raise ValueError(f"Expected a calibrated {config.patch_size}x{config.patch_size} SI residual fit for z{config.z_level}")
    pdf = torch.load(config.analysis_dir / f"z{config.z_level}" / "patch_mean_pdf.pt",
                     weights_only=True, map_location=device)
    PatchMeanSampler(pdf)
    generator = PatchRefiner(config.z_level, residual_vs=residual_fit.vs, residual_vh=residual_fit.vh).to(device)
    critic = PatchCritic(config.patch_size).to(device)
    probes = RandomHyperplanes(patch_size=config.patch_size).to(device)
    # Find export/interface problems before spending a training budget.
    with TemporaryDirectory() as directory:
        export_generator(generator, directory, normalization=normalization)
    config.model_run_dir.mkdir(parents=True, exist_ok=False)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    document = dict(config=asdict(config), sampling_policy=SAMPLING_POLICY,
                    patch_calibration=asdict(calibration),
                    elevation_normalization=normalization)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(document, default=str, indent=2) + "\n")
    torch.save(pdf.cpu(), config.model_run_dir / "patch_mean_pdf.pt")
    gopt = torch.optim.Adam(generator.parameters(), lr=config.learning_rate)
    copt = torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(0., 0.9))
    writer = SummaryWriter(str(config.run_dir))
    try:
        loader = PatchLoaderStage(z_level=config.z_level, patch_size=config.patch_size, patches_per_batch=config.candidates_per_batch,
                                  target_attr="candidate_patches", base_dir=config.base_dir, device=device)
        selector = SelectPatchesStage(config, pdf, noise_std=calibration.noise_std_m / normalization["std_m"])
        stages = [loader, selector, TrainStage(generator, critic, probes, gopt, copt, config),
                  LogStage(config, generator, critic, writer, normalization),
                  CheckpointStage(config, generator, critic, gopt, copt, normalization)]
        TrainingLoop(stages, StepData, config.num_steps).run()
        # Periodic/final eager weights are durable even if PT2 validation fails.
        paths = export_generator(generator, config.model_run_dir, normalization=normalization)
        update_latest_symlink(config.model_level_dir, config.model_run_dir)
        print(f"Exported stochastic patch refiner to {config.model_run_dir}")
        return paths
    finally:
        writer.close()


def main(argv=None):
    defaults = PatchRefinerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    z_levels = range(1, 11)
    parser.add_argument("--z-level", type=int, choices=z_levels, metavar="N",
                        help="Train only zoom N (1–10). By default, train all ten zooms in order.")
    for item in fields(defaults):
        if item.name == "z_level":
            continue
        value = getattr(defaults, item.name)
        if isinstance(value, bool):
            parser.add_argument("--" + item.name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=value)
            continue
        parser.add_argument("--" + item.name.replace("_", "-"),
                            type=Path if isinstance(value, Path) else type(value), default=value)
    options = vars(parser.parse_args(argv))
    z_level = options.pop("z_level")
    if z_level is not None:
        return train_patch_refiner(PatchRefinerConfig(z_level=z_level, **options))
    return [train_patch_refiner(PatchRefinerConfig(z_level=z, **options)) for z in z_levels]


if __name__ == "__main__":
    main()
