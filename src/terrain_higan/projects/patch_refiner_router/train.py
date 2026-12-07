"""Train a FABDEM versus generated-terrain classifier for one refinement zoom."""

import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path

import torch
from torch.nn import functional as F

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.patch_refiner_router.config import CALIBRATION_Z_LEVEL, PARENT_SIZE, PatchRefinerRouterConfig
from terrain_higan.projects.patch_refiner_router.data import build_training_loader, open_batches
from terrain_higan.projects.patch_refiner_router.export import save_router
from terrain_higan.projects.patch_refiner_router.models import PatchRefinerRouter
from terrain_higan.projects.patch_refiner_router.visualization import weight_by_elevation_figure
from terrain_higan.training.latest import update_latest_symlink
from terrain_higan.training.patch_calibration import load_patch_calibration
from terrain_higan.training.training_loop import TrainingLoop


class TrainStage:
    def __init__(self, config, model, optimizer, batches, writer, device):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.batches = iter(batches)
        self.writer = writer
        self.device = device

    def run(self, context):
        patches, labels = next(self.batches)
        logits = self.model(patches.to(self.device, non_blocking=True))
        loss = F.binary_cross_entropy_with_logits(logits, labels.to(self.device, non_blocking=True))
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        step = context.step_number
        if step in (1, self.config.num_steps) or step % self.config.log_every_steps == 0:
            self.writer.add_scalar("loss/train_bce", loss.item(), step)


class ValidationStage:
    def __init__(self, config, model, batch, writer, normalization):
        self.config = config
        self.model = model
        self.patches, self.labels = batch
        self.writer = writer
        self.normalization = normalization
        means = self.patches.mean(dim=(1, 2, 3)).cpu().numpy()
        self.elevations_m = means * normalization.std_m + normalization.mean_m
        self.source_labels = self.labels.cpu().numpy()

    @torch.inference_mode()
    def run(self, context):
        step = context.step_number
        if step not in (1, self.config.num_steps) and step % self.config.validation_every_steps:
            return
        from terrain_higan.visualization import elevation_to_terrain_rgb

        logits = self.model.logits(self.patches)
        probabilities = logits.sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits, self.labels)
        self.writer.add_scalar("loss/validation_bce", loss.item(), step)
        self.writer.add_figure("fabdem_weight/by_elevation", weight_by_elevation_figure(
            self.elevations_m, probabilities.cpu().numpy(), self.source_labels,
        ), step)
        for name, label in (("fabdem", 1), ("generated", 0)):
            mask = self.labels == label
            scores = probabilities[mask]
            accuracy = ((scores >= 0.5) == bool(label)).float().mean()
            self.writer.add_scalar(f"accuracy/validation_{name}", accuracy.item(), step)
            self.writer.add_histogram(f"fabdem_weight/{name}", scores.cpu(), step)
            index = (scores - 0.5).abs().argmin()
            patch = self.patches[mask][index, 0].cpu()
            meters = patch * self.normalization.std_m + self.normalization.mean_m
            preview = meters.repeat_interleave(16, dim=0).repeat_interleave(16, dim=1)
            self.writer.add_image(f"validation/uncertain_{name}", elevation_to_terrain_rgb(preview), step)


def _train_router(config, device):
    from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(config.seed)
    normalization = load_elevation_normalization()
    calibration = load_patch_calibration(CALIBRATION_Z_LEVEL, stats_dir=config.calibration_dir)
    fit = calibration.asinh.structure
    if calibration.patch_size != 2 * PARENT_SIZE or fit is None:
        raise ValueError("Expected a z11 FABDEM structure fit from 10x10 patches")
    model = PatchRefinerRouter(structure_vs=fit.vs, structure_vh=fit.vh).to(device)
    train, validation = open_batches(config, normalization)
    validation_count = min(config.validation_patches_per_class, validation.count_per_class)
    validation_batch = tuple(tensor.to(device) for tensor in validation.sample(validation_count))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    config.model_run_dir.mkdir(parents=True, exist_ok=False)
    config.run_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "config": asdict(config),
        "calibration_z_level": CALIBRATION_Z_LEVEL,
        "structure_fit": asdict(fit),
        "elevation_normalization": asdict(normalization),
        "predecessor_dir": config.predecessor_dir,
        "positive_class": "FABDEM",
        "validation_patches_per_class": validation_count,
    }
    (config.model_run_dir / "training_config.json").write_text(json.dumps(settings, default=str, indent=2) + "\n")
    print(f"TensorBoard logs: {config.run_dir}", flush=True)
    with SummaryWriter(str(config.run_dir)) as writer:
        loader = build_training_loader(config, train, device=device)
        stages = [TrainStage(config, model, optimizer, loader, writer, device),
                  ValidationStage(config, model, validation_batch, writer, normalization)]
        TrainingLoop(stages, type(None), config.num_steps).run()
    checkpoint = config.model_run_dir / "router.pt"
    save_router(model, checkpoint, z_level=config.z_level, normalization=asdict(normalization))
    update_latest_symlink(config.model_level_dir, config.model_run_dir)
    print(f"Published patch refiner router to {checkpoint}", flush=True)
    return checkpoint


def train_router(config):
    device = torch.device(config.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        raise ValueError("Training requires an available explicitly selected CUDA device, e.g. cuda:0")
    torch.cuda.set_device(device)
    return _train_router(config, device)


def main(argv=None):
    defaults = PatchRefinerRouterConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    for field in fields(defaults):
        value = getattr(defaults, field.name)
        parser.add_argument("--" + field.name.replace("_", "-"),
                            type=Path if isinstance(value, Path) else type(value), default=value)
    return train_router(PatchRefinerRouterConfig(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
