"""Build training calibration and patch-mean PDFs without research analysis code."""
import argparse
from dataclasses import asdict
import json

import numpy as np
import torch

from terrain_higan.constants import SYNTHETIC_SOURCE_Z_LEVEL, SYNTHETIC_STD_SCALES
from terrain_higan.dataset_stats import DEFAULT_STATS_DIR, TerrainStats, ElevationNormalization, load_dataset_stats, load_elevation_normalization
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR, _discover_shards
from terrain_higan.models.zn_training_constants import PATCH_SIZES

BATCH_SIZE = 8192
CALIBRATION_PATCHES = 64000
SAMPLE_SEED = 20260719


def _pooled_parent(patches, z):
    if z == 0:
        return patches.mean((2, 3), keepdims=True)
    count, channels, height, width = patches.shape
    pooled = patches.reshape(count, channels, height // 2, 2, width // 2, 2).mean((3, 5))
    return pooled.repeat(2, axis=2).repeat(2, axis=3)


def _divisor(values):
    values = values.flatten()
    if not np.any(values):
        raise ValueError("Cannot calibrate a dataset with no spatial variation")
    low, high = np.finfo(np.float64).eps, float(np.max(np.abs(values)))
    for _ in range(48):
        middle = (low + high) / 2
        if np.arcsinh(values / middle).std() > 1:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _pdf(means):
    bandwidth = max(float(means.std()) * len(means) ** -0.2, 1e-6)
    edges = np.linspace(means.min() - 4 * bandwidth, means.max() + 4 * bandwidth, 4097)
    step = edges[1] - edges[0]
    counts, _ = np.histogram(means, edges)
    radius = min(4095, max(1, int(np.ceil(4 * bandwidth / step))))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) * step / bandwidth) ** 2)
    kernel /= kernel.sum()
    density = np.convolve(counts / (len(means) * step), kernel, mode="full")[radius:radius + 4096]
    density /= density.sum() * step
    return torch.tensor(np.stack(((edges[:-1] + edges[1:]) / 2, density)), dtype=torch.float32)


def generate_dataset_stats(z: int) -> None:
    """Replace data/stats/zN calibration and PDF; configure synthetic levels internally."""
    if not 0 <= z <= 20:
        raise ValueError("z must be in 0..20")
    if z != 0:
        z0_path = DEFAULT_STATS_DIR / "z0" / "stats.json"
        if not z0_path.is_file() or json.loads(z0_path.read_text())["format_version"] != 2:
            generate_dataset_stats(0)
    source_z = min(z, SYNTHETIC_SOURCE_Z_LEVEL)
    size = PATCH_SIZES[z]
    paths = _discover_shards(DEFAULT_ETOPO_BASE_DIR, source_z, size)
    rng = np.random.default_rng(SAMPLE_SEED)
    samples, priorities = [], np.empty(0)
    count, mean, m2 = 0, 0.0, 0.0
    minimum, maximum = float("inf"), -float("inf")
    residual_min, residual_max = float("inf"), -float("inf")
    patch_count = 0
    for path in paths:
        shard = np.memmap(path, dtype=np.float32, mode="r")
        if shard.size % (size * size):
            raise ValueError(f"Incomplete patch in {path}")
        shard = shard.reshape(-1, 1, size, size)
        for start in range(0, len(shard), BATCH_SIZE):
            raw = np.array(shard[start:start + BATCH_SIZE], dtype=np.float64)
            target = raw
            parent_source = raw
            if z > source_z:
                patch_mean = raw.mean((2, 3), keepdims=True)
                target = patch_mean + (raw - patch_mean) * SYNTHETIC_STD_SCALES[z - source_z - 1]
                if z > source_z + 1:
                    parent_source = patch_mean + (raw - patch_mean) * SYNTHETIC_STD_SCALES[z - source_z - 2]
            parent = _pooled_parent(parent_source, z)
            residual = target - parent
            residual_min = min(residual_min, float(residual.min()))
            residual_max = max(residual_max, float(residual.max()))
            n, batch_mean = target.size, float(target.mean())
            delta = batch_mean - mean
            m2 += float(((target - batch_mean) ** 2).sum()) + delta ** 2 * count * n / (count + n)
            mean += delta * n / (count + n)
            count += n
            patch_count += len(target)
            minimum, maximum = min(minimum, float(target.min())), max(maximum, float(target.max()))
            keys = rng.random(len(target))
            combined = np.concatenate((samples, target), axis=0) if len(samples) else target
            priorities = np.concatenate((priorities, keys))
            indices = np.argpartition(priorities, min(len(priorities), CALIBRATION_PATCHES) - 1)[:CALIBRATION_PATCHES]
            samples, priorities = combined[indices], priorities[indices]
    std = (m2 / count) ** 0.5
    if std <= 0:
        raise ValueError("Dataset elevation variance is zero")
    normalization = ElevationNormalization(mean, std) if z == 0 else load_elevation_normalization()
    normalized = (samples - normalization.mean_m) / normalization.std_m
    deviations = normalized - normalized.mean((2, 3), keepdims=True)
    # Reconstruct the previous synthetic target in the shared z0-normalized units.
    source = normalized
    if z > source_z:
        ratio = (1.0 if z == source_z + 1 else SYNTHETIC_STD_SCALES[z-source_z-2]) / SYNTHETIC_STD_SCALES[z-source_z-1]
        source = normalized.mean((2, 3), keepdims=True) + deviations * ratio
    parent = _pooled_parent(source, z)
    stats = TerrainStats(z, mean, std, _divisor(normalized - parent), _divisor(deviations),
                         patch_count, (minimum-normalization.mean_m)/normalization.std_m,
                         (maximum-normalization.mean_m)/normalization.std_m,
                         residual_min/normalization.std_m, residual_max/normalization.std_m)
    output = DEFAULT_STATS_DIR / f"z{z}"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(_pdf(normalized.mean((1, 2, 3))), output / "patch_mean_pdf.pt")
    (output / "stats.json").write_text(json.dumps({
        "format_version": 2, "normalization": asdict(normalization), "normalization_z_level": 0,
        "source_z_level": source_z, "patch_size": size,
        "sample_seed": SAMPLE_SEED, "population_std_correction": 0,
        "deviation_scale": SYNTHETIC_STD_SCALES[z - source_z - 1] if z > source_z else 1.0,
        "divisor_method": "population_std(asinh(values / divisor)) = 1",
        "calibration_patch_count": len(samples), "stats": asdict(stats),
    }, indent=2) + "\n")
    load_dataset_stats.cache_clear()
    print(f"Wrote dataset stats to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("z", type=int)
    generate_dataset_stats(parser.parse_args().z)
