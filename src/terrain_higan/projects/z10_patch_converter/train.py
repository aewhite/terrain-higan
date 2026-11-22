"""Calibrate once, then train fresh real-z10 converters for z11 through z20."""
import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path

import numpy as np
import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.z10_patch_converter.calculate_stats import (
    calculate_stats, predict_asinh_scale, predict_dct_log_mean,
    predict_dct_smooth_log_mean, predict_dct_smoothing_epsilon,
)
from terrain_higan.projects.z10_patch_converter.checkpoints import save_checkpoint
from terrain_higan.projects.z10_patch_converter.config import PatchConverterConfig
from terrain_higan.projects.z10_patch_converter.data import SAMPLING_POLICY, SelectPatchesStage
from terrain_higan.projects.z10_patch_converter.losses import DCTMeanLoss
from terrain_higan.projects.z10_patch_converter.models import PatchConverter
from terrain_higan.projects.z10_patch_converter.stages import StepData, TrainStage, LogStage
from terrain_higan.training.patch_loader_stage import PatchLoaderStage
from terrain_higan.training.training_loop import TrainingLoop, TrainingContext


def validate_stats(stats, config):
    if (stats.get("format_version") != 4
            or stats.get("sampling", {}).get("policy") != SAMPLING_POLICY
            or "patch_mean_pdfs" not in stats):
        raise ValueError("Calibration uses an older DCT/sampling policy; run with --recalculate-stats")
    if stats["elevation_normalization"] != asdict(load_elevation_normalization()):
        raise ValueError("Saved calibration and current global z0 normalization differ")
    for name in ("central_fraction", "cap_stddevs"):
        if stats["sampling"][name] != getattr(config, name):
            raise ValueError(f"Calibration/training {name} differ; recalculate stats with matching settings")
    for zoom in (10, *config.z_levels):
        if not np.isfinite(predict_asinh_scale(stats, zoom)):
            raise ValueError(f"Nonfinite asinh calibration at z{zoom}")
        target = predict_dct_log_mean(stats, zoom)
        if target.shape != (99,) or not np.isfinite(target).all():
            raise ValueError(f"Invalid DCT calibration at z{zoom}")
        smooth_target = predict_dct_smooth_log_mean(stats, zoom)
        epsilon = predict_dct_smoothing_epsilon(stats, zoom)
        if (smooth_target.shape != (99,) or not np.isfinite(smooth_target).all()
                or epsilon.shape != (99,) or not np.isfinite(epsilon).all() or (epsilon <= 0).any()):
            raise ValueError(f"Invalid smoothed DCT calibration at z{zoom}")


def prepare_stats(config):
    if config.recalculate_stats or not config.stats_path.exists():
        stats = calculate_stats(
            base_dir=config.base_dir, candidates_per_level=config.calibration_candidates,
            selected_per_level=config.calibration_selected, analysis_dir=config.analysis_dir,
            central_fraction=config.central_fraction, cap_stddevs=config.cap_stddevs, seed=config.seed)
        config.stats_path.parent.mkdir(parents=True, exist_ok=True)
        config.stats_path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    else:
        stats = json.loads(config.stats_path.read_text())
    validate_stats(stats, config)
    return stats


class CheckpointStage:
    def __init__(self, path, model, optimizer, stats, config, target_zoom, device):
        self.path, self.model, self.optimizer = path, model, optimizer
        self.stats, self.config, self.target_zoom, self.device = stats, config, target_zoom, device

    def run(self, context):
        step = context.step_number
        if step % self.config.checkpoint_every_steps == 0 or step == self.config.num_steps:
            save_checkpoint(self.path, model=self.model, optimizer=self.optimizer, stats=self.stats,
                            config=json.loads(json.dumps(asdict(self.config), default=str)),
                            target_zoom=self.target_zoom, step=step, device=self.device)


def train_target(config, stats, target_zoom, device, resume=None):
    from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(config.seed + target_zoom)
    model = PatchConverter(predict_asinh_scale(stats, 10), predict_asinh_scale(stats, target_zoom)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = DCTMeanLoss(predict_dct_smooth_log_mean(stats, target_zoom),
                            predict_dct_smoothing_epsilon(stats, target_zoom)).to(device)
    start_step = 0
    run_name = config.run_name
    if resume is not None:
        if resume["target_zoom"] != target_zoom:
            raise ValueError("Resume checkpoint has a different target zoom")
        for name in ("seed", "learning_rate", "difference_weight", "patches_per_batch",
                     "candidates_per_batch", "central_fraction", "cap_stddevs", "base_dir", "max_grad_norm"):
            current = getattr(config, name)
            if isinstance(current, Path):
                current = str(current)
            if resume["config"][name] != current:
                raise ValueError(f"Resume requires the saved {name}")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        start_step, run_name = resume["step"], resume["config"]["run_name"]
        if start_step >= config.num_steps:
            raise ValueError("Resume num_steps must exceed completed steps")
    # Preserve the original run identity in subsequent checkpoints.
    config.run_name = run_name
    model_dir = config.model_dir / f"z{target_zoom}" / run_name
    run_dir = config.run_root / f"z{target_zoom}" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    (model_dir / "config.json").write_text(json.dumps(asdict(config), default=str, indent=2) + "\n")
    pdf = torch.tensor(stats["patch_mean_pdfs"]["10"], dtype=torch.float32)
    loader = PatchLoaderStage(z_level=10, patch_size=10, patches_per_batch=config.candidates_per_batch,
                               target_attr="candidate_patches", base_dir=config.base_dir, device=device)
    if start_step:
        # Shards are deterministic. Replay only reads, not selection or optimization,
        # to recover the exact candidate position without touching shared loader code.
        print(f"Restoring shard position after {start_step:,} batches", flush=True)
        replay = TrainingContext(0, StepData())
        for _ in range(start_step):
            loader.run(replay)
        torch.set_rng_state(resume["torch_rng"])
        torch.cuda.set_rng_state(resume["cuda_rng"], device)
    checkpoint = model_dir / "checkpoint.pt"
    writer = SummaryWriter(str(run_dir), purge_step=start_step + 1 if start_step else None)
    try:
        stages = [loader, SelectPatchesStage(pdf.to(device), config.patches_per_batch,
                                             central_fraction=config.central_fraction, cap_stddevs=config.cap_stddevs),
                  TrainStage(model, criterion, optimizer, config.difference_weight, config.max_grad_norm),
                  LogStage(criterion, writer, config, stats["elevation_normalization"]),
                  CheckpointStage(checkpoint, model, optimizer, stats, config, target_zoom, device)]
        loop = TrainingLoop(stages, StepData, config.num_steps)
        loop.context.step_number = start_step
        print(f"Training real z10 → z{target_zoom}; artifacts: {model_dir}", flush=True)
        loop.run()
    finally:
        writer.close()
    return checkpoint


def train_converters(config):
    device = torch.device(config.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Training requires an available explicitly selected CUDA device, e.g. cuda:0")
    torch.cuda.set_device(device)
    resume = None
    if config.resume is not None:
        resume = torch.load(config.resume, weights_only=True, map_location="cpu")
        stats = resume["stats"]
        validate_stats(stats, config)
    else:
        stats = prepare_stats(config)
    return {z: train_target(config, stats, z, device, resume=resume) for z in config.z_levels}


def main(argv=None):
    defaults = PatchConverterConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    for item in fields(defaults):
        value = getattr(defaults, item.name)
        option = "--" + item.name.replace("_", "-")
        if item.name == "z_levels":
            parser.add_argument(option, type=int, nargs="+", choices=range(11, 21), default=value)
        elif item.name == "resume":
            parser.add_argument(option, type=Path)
        elif isinstance(value, bool):
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(option, type=Path if isinstance(value, Path) else type(value), default=value)
    train_converters(PatchConverterConfig(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
