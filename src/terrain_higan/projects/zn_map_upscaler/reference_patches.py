"""Sample frozen-upscaler references from random predecessor-map crops."""

from dataclasses import asdict
import json

import numpy as np
import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.normalization import fit_asinh_divisor
from terrain_higan.projects.scale_invariant_upscaler.export import load_generator
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig


def parent_patch_batches(config, *, sample_count, device, seed):
    paths = sorted(config.input_map_source_dir.glob("maps_*.npy"))
    if not paths:
        raise FileNotFoundError(f"No materialized map batches found in {config.input_map_source_dir}")
    maps = [np.load(path, mmap_mode="r") for path in paths]
    offsets = np.concatenate(([0], np.cumsum([len(batch) for batch in maps])))
    random = np.random.default_rng(seed)
    remaining = sample_count
    crop_offsets = np.arange(5)
    while remaining:
        count = min(remaining, config.patches_per_batch)
        candidate_count = max(count, config.input_maps_per_batch)
        map_indices = random.integers(offsets[-1], size=candidate_count)
        batch_indices = np.searchsorted(offsets[1:], map_indices, side="right")
        patches = np.empty((candidate_count, 1, 5, 5), dtype=np.float32)
        for batch_index in np.unique(batch_indices):
            selected = batch_indices == batch_index
            source = maps[batch_index]
            local_indices = map_indices[selected] - offsets[batch_index]
            rows = random.integers(source.shape[-2] - 4, size=len(local_indices))
            columns = random.integers(source.shape[-1] - 4, size=len(local_indices))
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


@torch.inference_mode()
def calibrate_reference_patch_scale(config, *, sample_count, device, seed):
    """Save SIU input calibration from parents, independently of target stats."""
    centered = torch.empty(sample_count, 1, 5, 5, dtype=torch.float64, device=device)
    offset = 0
    for parents in parent_patch_batches(config, sample_count=sample_count, device=device, seed=seed):
        values = parents.double()
        centered[offset:offset + len(parents)] = values - values.mean((-2, -1), keepdim=True)
        offset += len(parents)
    scale = 1 / fit_asinh_divisor(centered)
    path = config.siu_input_scale_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(
        reference_z_level=config.z_level,
        input_map_source_dir=str(config.input_map_source_dir.resolve()),
        calibration_patch_count=sample_count, sample_seed=seed,
        siu_patch_scale=scale, siu_asinh_divisor=1 / scale,
        siu_normalization="asinh",
    ), indent=2) + "\n")
    return scale


def load_reference_patch_scale(config):
    path = config.siu_input_scale_path
    try:
        document = json.loads(path.read_text())
        if document.get("siu_normalization") != "asinh":
            raise ValueError(f"Regenerate SIU input calibration for z{config.z_level} with asinh normalization")
        return document["siu_patch_scale"]
    except (FileNotFoundError, KeyError):
        raise ValueError(f"Missing SIU input calibration in {path}; run dataset stats generation for z{config.z_level}") from None


def load_reference_upscaler(config, *, device, patch_scale=None):
    """Load the current SIU and register destination-zoom calibration once."""
    checkpoint = config.scale_invariant_upscaler_path.resolve(strict=True)
    generator = load_generator(checkpoint, device=device,
                               expected_normalization=asdict(load_elevation_normalization()))
    if patch_scale is None:
        patch_scale = load_reference_patch_scale(config)
    generator.set_patch_scale(config.z_level, patch_scale)
    return generator.requires_grad_(False)


def upscale_reference_patches(generator, parents, noise, z_level):
    """SIU uses one calibrated level scale internally, preserving original means."""
    levels = torch.full((len(parents),), z_level, dtype=torch.long, device=parents.device)
    return generator(parents, noise, levels)


@torch.inference_mode()
def reference_patch_batches(config, *, sample_count, device, seed, patch_scale=None):
    if config.z_level <= 10 or sample_count <= 0:
        raise ValueError("Reference sampling requires z11+ and a positive sample_count")
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        generator = load_reference_upscaler(config, device=device, patch_scale=patch_scale)
        for parents in parent_patch_batches(config, sample_count=sample_count, device=device, seed=seed):
            noise = torch.randn(len(parents), *generator.noise_shape, device=device)
            yield upscale_reference_patches(generator, parents, noise, config.z_level), parents
