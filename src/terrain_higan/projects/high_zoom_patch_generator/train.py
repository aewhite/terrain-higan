"""Train a noise-driven z11+ generator against predecessor maps and a frozen refiner."""
import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.high_zoom_patch_generator.config import HighZoomConfig
from terrain_higan.projects.high_zoom_patch_generator.data import calibrate_predecessor, PredecessorStage
from terrain_higan.projects.high_zoom_patch_generator.export import export_generator, file_sha256
from terrain_higan.projects.high_zoom_patch_generator.models import HighZoomGenerator, CoarseCritic, DetailCritic
from terrain_higan.projects.high_zoom_patch_generator.stages import StepData, TrainStage, LogStage, CheckpointStage
from terrain_higan.projects.stochastic_patch_refiner.export import load_generator as load_refiner
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.training.training_loop import TrainingLoop


def train_high_zoom_generator(config):
    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(config.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Training requires an available explicitly selected CUDA device, e.g. cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(config.seed)
    normalization = asdict(load_elevation_normalization())
    refiner_path = config.refiner_path.resolve(strict=True)
    refiner = load_refiner(refiner_path, device=device, expected_normalization=normalization)
    calibration = calibrate_predecessor(config, normalization, device)
    provenance = dict(
        refiner=dict(path=str(refiner_path), sha256=file_sha256(refiner_path), format_version=refiner.format_version),
        predecessor=calibration["predecessor"], detail_scale_policy="refiner_parent_relative_no_extra_zoom_scaling",
        critic_normalization="detached_generator_inverse_scales",
        detail_gradient="live_candidate_pooled_residual_detached_parent_conditioning",
        mean_control="independent_pair_conditional_bias_detached_amplitude_scales_in_predecessor_units",
        hyperplane_loss="coarse_5x5_and_teacher_10x10_centered_patches_detached_reference_projection_mean_std",
        calibration={key: calibration[key] for key in ("divisor", "sample_count", "seed")},
    )
    generator = HighZoomGenerator().to(device)
    coarse = CoarseCritic().to(device)
    detail = DetailCritic().to(device)
    coarse_probes = RandomHyperplanes(patch_size=5).to(device)
    fine_probes = RandomHyperplanes(patch_size=10).to(device)
    export_args = dict(z_level=config.z_level, normalization=normalization, calibration=calibration, provenance=provenance)
    with TemporaryDirectory() as directory:
        export_generator(generator, directory, **export_args)
    config.model_run_dir.mkdir(parents=True, exist_ok=False)
    config.run_dir.mkdir(parents=True, exist_ok=True)
    (config.model_run_dir / "training_config.json").write_text(json.dumps(asdict(config), default=str, indent=2) + "\n")
    torch.save(calibration, config.model_run_dir / "calibration.pt")
    (config.model_run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0., 0.9))
                  for name, model in (("generator", generator), ("coarse", coarse), ("detail", detail))}
    writer = SummaryWriter(str(config.run_dir))
    try:
        stages = [
            PredecessorStage(config, calibration["mean_pdf"], device),
            TrainStage(generator, coarse, detail, refiner, coarse_probes, fine_probes, optimizers["generator"],
                       optimizers["coarse"], optimizers["detail"], config, mean_divisor=calibration["divisor"]),
            LogStage(config, generator, refiner, writer, normalization),
            CheckpointStage(config, generator, coarse, detail, optimizers, normalization, calibration, provenance),
        ]
        TrainingLoop(stages, StepData, config.num_steps).run()
        paths = export_generator(generator, config.model_run_dir, **export_args)
        temporary_latest = config.model_run_dir.parent / ".latest.tmp"
        temporary_latest.unlink(missing_ok=True)
        temporary_latest.symlink_to(config.run_name, target_is_directory=True)
        temporary_latest.replace(config.model_run_dir.parent / "latest")
        print(f"Exported z{config.z_level} patch generator to {config.model_run_dir}")
        return paths
    finally:
        writer.close()


def main(argv=None):
    defaults = HighZoomConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    for item in fields(defaults):
        value = getattr(defaults, item.name)
        parser.add_argument("--" + item.name.replace("_", "-"),
                            type=Path if isinstance(value, Path) or item.name == "predecessor_dir" else type(value),
                            default=value)
    return train_high_zoom_generator(HighZoomConfig(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
