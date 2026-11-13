"""Build calibration from physical shards or frozen patch-upscaler references."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from terrain_higan.etopo.normalization import fit_asinh_divisor as _divisor

from terrain_higan.etopo.dct_scaling import (
    MAGNITUDE_FLOOR, dct_basis,
)
from terrain_higan.dataset_stats import (
    DEFAULT_STATS_DIR, TerrainStats, ElevationNormalization, load_dataset_stats,
    load_elevation_normalization,
)
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR, _discover_shards
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.paths import DEFAULT_DATA_DIR
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.reference_patches import reference_patch_batches, calibrate_reference_patch_scale

BATCH_SIZE = 8192
CALIBRATION_PATCHES = 2_000_000
SAMPLE_SEED = 20260719
DCT_SAMPLE_PATCHES = 2_000_000


def _stats_device(device=None) -> torch.device:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


@torch.inference_mode()
def compute_dct_shift(device=None) -> np.ndarray:
    """Estimate augmented z10-minus-z9 AC log magnitudes; save only the shift."""
    normalization = load_elevation_normalization()
    device = _stats_device(device)
    basis = torch.tensor(dct_basis(), dtype=torch.float64, device=device)
    means = []
    for z in (9, 10):
        paths = _discover_shards(DEFAULT_ETOPO_BASE_DIR, z, 10)
        counts = []
        for path in paths:
            if path.stat().st_size % 400:
                raise ValueError(f"Incomplete 10x10 patch in {path}")
            counts.append(path.stat().st_size // 400)
        if sum(counts) < DCT_SAMPLE_PATCHES:
            raise ValueError(f"z{z} needs {DCT_SAMPLE_PATCHES:,} patches for DCT shifts; found {sum(counts):,}")
        rng = np.random.default_rng(SAMPLE_SEED)
        ids = np.sort(rng.choice(sum(counts), size=DCT_SAMPLE_PATCHES, replace=False))
        log_sum = torch.zeros((10, 10), dtype=torch.float64, device=device)
        offset = 0
        for path, count in zip(paths, counts):
            selected = ids[np.searchsorted(ids, offset):np.searchsorted(ids, offset + count)] - offset
            offset += count
            if not len(selected):
                continue
            shard = np.memmap(path, dtype=np.float32, mode="r", shape=(count, 10, 10))
            for start in range(0, len(selected), BATCH_SIZE):
                patches = torch.as_tensor(shard[selected[start:start + BATCH_SIZE]], device=device,
                                          dtype=torch.float64)
                patches = (patches - normalization.mean_m) / normalization.std_m
                # Center to keep flat patches exactly zero in every AC cell.
                patches -= patches.mean((-2, -1), keepdim=True)
                for rotation in range(4):
                    rotated = torch.rot90(patches, rotation, dims=(-2, -1))
                    for oriented in (rotated, rotated.flip(-1)):
                        coefficients = basis @ oriented @ basis.T
                        log_sum += coefficients.abs().clamp_min(MAGNITUDE_FLOOR).log().sum(dim=0)
        means.append(log_sum / (8 * DCT_SAMPLE_PATCHES))
    shift = (means[1] - means[0]).cpu().numpy()
    shift[0, 0] = 0
    ac = shift.ravel()[1:]
    print(f"DCT log-magnitude shift: {ac.min():.6g} to {ac.max():.6g}")
    nonnegative = shift >= 0
    nonnegative[0, 0] = False
    if nonnegative.any():
        print(f"Unexpected nonnegative AC shifts: {np.argwhere(nonnegative).tolist()}")
    return shift


def _pooled_parent(patches, z):
    if z == 0:
        return patches.mean((2, 3), keepdim=True)
    return F.interpolate(F.avg_pool2d(patches, 2, 2), scale_factor=2, mode="nearest")


def _pdf(means):
    bandwidth = max(means.std(correction=0).item() * len(means) ** -0.2, 1e-6)
    edges = torch.linspace(means.min().item() - 4 * bandwidth, means.max().item() + 4 * bandwidth,
                           4097, device=means.device, dtype=means.dtype)
    step = edges[1] - edges[0]
    counts = torch.histc(means, bins=4096, min=edges[0].item(), max=edges[-1].item())
    radius = min(4095, max(1, int(np.ceil(4 * bandwidth / step.item()))))
    offsets = torch.arange(-radius, radius + 1, device=means.device, dtype=means.dtype)
    kernel = torch.exp(-0.5 * (offsets * step / bandwidth).square())
    kernel /= kernel.sum()
    density = F.conv1d((counts / (len(means) * step))[None, None],
                       kernel[None, None], padding=radius).flatten()
    density /= density.sum() * step
    return torch.stack(((edges[:-1] + edges[1:]) / 2, density)).to(device="cpu", dtype=torch.float32)


def _physical_batches(paths, size):
    for path in paths:
        shard = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, 1, size, size)
        for start in range(0, len(shard), BATCH_SIZE):
            yield torch.from_numpy(np.array(shard[start:start + BATCH_SIZE])), None


@torch.inference_mode()
def generate_dataset_stats(
    z: int, *, device=None, maps_dir: Path = DEFAULT_DATA_DIR / "maps",
    scale_invariant_upscaler_path: Path | None = None,
) -> None:
    """Replace zN calibration/PDF; z11+ upscales random predecessor-map crops."""
    if not 0 <= z <= 20:
        raise ValueError("z must be in 0..20")
    device = _stats_device(device)
    print(f"Generating z{z} dataset stats on {device}")
    if z != 0:
        z0_path = DEFAULT_STATS_DIR / "z0" / "stats.json"
        if not z0_path.is_file():
            generate_dataset_stats(0, device=device)
    normalization = load_elevation_normalization() if z else None
    size = PATCH_SIZES[z]
    reference_config = None
    if z > 10:
        reference_config = ZnUpscalerConfig(
            z_level=z, maps_dir=Path(maps_dir), analysis_dir=DEFAULT_STATS_DIR,
            scale_invariant_upscaler_path=scale_invariant_upscaler_path,
        )
        source_z = z - 1
        sample_count = CALIBRATION_PATCHES
        sample_ids = np.arange(sample_count)
        reference_patch_scale = calibrate_reference_patch_scale(
            reference_config, sample_count=sample_count, device=device, seed=SAMPLE_SEED,
        )
        batches = reference_patch_batches(reference_config, sample_count=sample_count,
                                          device=device, seed=SAMPLE_SEED, patch_scale=reference_patch_scale)
    else:
        source_z = z
        paths = _discover_shards(DEFAULT_ETOPO_BASE_DIR, z, size)
        counts = []
        for path in paths:
            if path.stat().st_size % (4 * size * size):
                raise ValueError(f"Incomplete patch in {path}")
            counts.append(path.stat().st_size // (4 * size * size))
        rng = np.random.default_rng(SAMPLE_SEED)
        sample_count = min(sum(counts), CALIBRATION_PATCHES)
        sample_ids = np.sort(rng.choice(sum(counts), size=sample_count, replace=False))
        batches = _physical_batches(paths, size)
    # Cache the actual stochastic outputs on the host; do not regenerate fit samples.
    samples = np.empty((sample_count, 1, size, size), dtype=np.float32)
    parents = np.empty((sample_count, 1, 5, 5), dtype=np.float32) if z > 10 else None
    mean, m2 = torch.zeros(2, dtype=torch.float64, device=device).unbind()
    minimum, residual_min, deviation_min = torch.full((3,), float("inf"), dtype=torch.float64, device=device).unbind()
    maximum, residual_max, deviation_max = torch.full((3,), -float("inf"), dtype=torch.float64, device=device).unbind()
    count = 0
    patch_count = 0
    for batch, parent_patches in batches:
        first, last = np.searchsorted(sample_ids, [patch_count, patch_count + len(batch)])
        selected = sample_ids[first:last] - patch_count
        samples[first:last] = batch.cpu().numpy()[selected]
        target = batch.to(device=device, dtype=torch.float64)
        if parent_patches is not None:
            parents[first:last] = parent_patches.cpu().numpy()[selected]
            target = target * normalization.std_m + normalization.mean_m
            parent = F.interpolate(parent_patches.double(), scale_factor=2, mode="nearest")
            parent = parent * normalization.std_m + normalization.mean_m
        else:
            parent = _pooled_parent(target, z)
        deviation = target - target.mean((2, 3), keepdim=True)
        deviation_min = torch.minimum(deviation_min, deviation.min())
        deviation_max = torch.maximum(deviation_max, deviation.max())
        residual = target - parent
        residual_min = torch.minimum(residual_min, residual.min())
        residual_max = torch.maximum(residual_max, residual.max())
        n, batch_mean = target.numel(), target.mean()
        delta = batch_mean - mean
        m2 = m2 + ((target - batch_mean) ** 2).sum() + delta ** 2 * count * n / (count + n)
        mean = mean + delta * n / (count + n)
        count += n
        patch_count += len(target)
        minimum, maximum = torch.minimum(minimum, target.min()), torch.maximum(maximum, target.max())
    std = (m2 / count).sqrt().item()
    mean = mean.item()
    if std <= 0:
        raise ValueError("Dataset elevation variance is zero")
    normalization = ElevationNormalization(mean, std) if z == 0 else normalization
    residuals = torch.empty(samples.shape, dtype=torch.float64, device=device)
    deviations = torch.empty_like(residuals)
    patch_means = torch.empty(sample_count, dtype=torch.float64, device=device)
    # Square symmetries permute these values (10 is divisible by pool size 2),
    # so moments, PDFs, and fitted divisors already match augmented training.
    for start in range(0, sample_count, BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        normalized = torch.as_tensor(samples[batch], dtype=torch.float64, device=device)
        if z <= 10:
            normalized = (normalized - normalization.mean_m) / normalization.std_m
        means = normalized.mean((2, 3), keepdim=True)
        deviations[batch] = normalized - means
        parent = (_pooled_parent(normalized, z) if parents is None else F.interpolate(
            torch.as_tensor(parents[batch], dtype=torch.float64, device=device), scale_factor=2, mode="nearest",
        ))
        residuals[batch] = normalized - parent
        patch_means[batch] = means.flatten()
    stats = TerrainStats(z, mean, std, _divisor(residuals), _divisor(deviations),
                         patch_count, (minimum.item()-normalization.mean_m)/normalization.std_m,
                         (maximum.item()-normalization.mean_m)/normalization.std_m,
                         residual_min.item()/normalization.std_m, residual_max.item()/normalization.std_m,
                         deviation_min.item()/normalization.std_m, deviation_max.item()/normalization.std_m)
    output = DEFAULT_STATS_DIR / f"z{z}"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(_pdf(patch_means), output / "patch_mean_pdf.pt")
    document = {
        "format_version": 3, "normalization": asdict(normalization), "normalization_z_level": 0,
        "source_z_level": source_z, "patch_size": size,
        "sample_seed": SAMPLE_SEED, "population_std_correction": 0,
        "divisor_method": "population_std(asinh(values / divisor)) = 1",
        "calibration_patch_count": len(samples), "stats": asdict(stats),
        "residual_baseline": "patch_mean" if z == 0 else "nearest(pooled target)",
    }
    if reference_config is not None:
        document.update(
            reference_source="scale_invariant",
            scale_invariant_upscaler_path=str(reference_config.scale_invariant_upscaler_path.resolve()),
            input_map_source_dir=str(reference_config.input_map_source_dir.resolve()),
            reference_sampling="mean_balanced_5x5",
            reference_normalization="SIU(parent, noise, z_levels); internal asinh normalization and linear nearest reconstruction",
            patches_per_batch=reference_config.patches_per_batch,
            reference_z_level=z,
            siu_patch_scale=reference_patch_scale,
            siu_normalization="asinh",
            siu_asinh_divisor=1 / reference_patch_scale,
            residual_baseline="nearest(selected 5x5 parent)",
        )
    (output / "stats.json").write_text(json.dumps(document, indent=2) + "\n")
    load_dataset_stats.cache_clear()
    print(f"Wrote dataset stats to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("z", type=int)
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available, otherwise CPU")
    parser.add_argument("--maps-dir", type=Path, default=DEFAULT_DATA_DIR / "maps")
    parser.add_argument("--scale-invariant-upscaler-path", type=Path)
    args = parser.parse_args()
    generate_dataset_stats(args.z, device=args.device, maps_dir=args.maps_dir,
                           scale_invariant_upscaler_path=args.scale_invariant_upscaler_path)
