"""Sample frozen refiner references from random predecessor-map crops."""

from dataclasses import asdict

import numpy as np
import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.stochastic_patch_refiner.export import load_generator
from terrain_higan.projects.stochastic_patch_refiner.models import frozen_refinement


def parent_patch_batches(config, *, sample_count, device, seed):
    paths = sorted(config.input_map_source_dir.glob("maps_*.npy"))
    if not paths:
        raise FileNotFoundError(f"No materialized map batches found in {config.input_map_source_dir}")
    maps = [np.load(path, mmap_mode="r") for path in paths]
    offsets = np.concatenate(([0], np.cumsum([len(batch) for batch in maps])))
    random = np.random.default_rng(seed)
    remaining = sample_count
    size = config.patch_size // 2
    crop_offsets = np.arange(size)
    while remaining:
        count = min(remaining, config.patches_per_batch)
        candidate_count = max(count, config.input_maps_per_batch)
        map_indices = random.integers(offsets[-1], size=candidate_count)
        batch_indices = np.searchsorted(offsets[1:], map_indices, side="right")
        patches = np.empty((candidate_count, 1, size, size), dtype=np.float32)
        for batch_index in np.unique(batch_indices):
            selected = batch_indices == batch_index
            source = maps[batch_index]
            local_indices = map_indices[selected] - offsets[batch_index]
            rows = random.integers(source.shape[-2] - size + 1, size=len(local_indices))
            columns = random.integers(source.shape[-1] - size + 1, size=len(local_indices))
            patches[selected, 0] = source[
                local_indices[:, None, None], 0,
                rows[:, None, None] + crop_offsets[None, :, None],
                columns[:, None, None] + crop_offsets[None, None, :],
            ]
        means = patches.mean(axis=(1, 2, 3), dtype=np.float64)
        _, edges = np.histogram(means, bins=100)
        labels = np.searchsorted(edges[1:-1], means, side="right")
        frequencies = np.bincount(labels, minlength=100)
        weights = 1.0 / frequencies[labels]
        selected = random.choice(candidate_count, count, replace=False, p=weights / weights.sum())
        parents = torch.from_numpy(patches[selected]).to(device)
        yield parents
        remaining -= count


def load_reference_refiner(path, *, device):
    return load_generator(path, device=device, expected_normalization=asdict(load_elevation_normalization()))


def load_configured_refiner(config, *, device):
    path = config.refiner_path
    zoom = config.refiner_z_level
    kind = "main refiner" if config.uses_main_refiner else "refiner"
    if config.use_fabdem_references:
        kind = "fallback refiner"
    if not path.is_file():
        raise FileNotFoundError(
            f"z{config.z_level} requires a trained z{zoom} {kind} at {path}. Train and export it first."
        )
    path = path.resolve(strict=True)
    refiner = load_reference_refiner(path, device=device)
    if refiner.z_level != zoom or refiner.patch_size != config.patch_size:
        raise ValueError(f"Expected a z{zoom} {kind} for {config.patch_size}x{config.patch_size} patches at {path}")
    return refiner, path


@torch.inference_mode()
def reference_patch_batches(config, *, sample_count, device, seed, refiner=None):
    if not config.uses_main_refiner or sample_count <= 0:
        raise ValueError("Reference sampling requires z11+ and a positive sample_count")
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        if refiner is None:
            refiner, _ = load_configured_refiner(config, device=device)
        for parents in parent_patch_batches(config, sample_count=sample_count, device=device, seed=seed):
            yield frozen_refinement(refiner, parents), parents
