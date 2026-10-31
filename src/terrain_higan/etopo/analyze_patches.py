"""Scan ETOPO patches, calibrate constants, and export reports and patch probes."""
from __future__ import annotations

import argparse
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR, _discover_shards
from terrain_higan.etopo.normalization import (
    ELEVATION_MEAN_M,
    ELEVATION_STD_M,
    SYNTHETIC_SOURCE_Z_LEVEL,
    SYNTHETIC_STD_SCALES,
    UPSCALE_STATS,
    denormalize_elevation,
    normalize_elevation,
    normalize_patch_deviations,
    scale_patch_deviations,
)
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.paths import DEFAULT_DATA_DIR

DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR / "analysis"
DEFAULT_SAMPLE_SIZE = 2_000_000
DEFAULT_BATCH_SIZE = 16_384
DEFAULT_SAMPLE_COUNT = 64_000
DEFAULT_SEED = 20260719
DEFAULT_GRID_SIZE = 4096
DEFAULT_HYPERPLANE_COUNT = 16
HYPERPLANE_FIT_ATTEMPTS = 8
HISTOGRAM_CHUNK_VALUES = 4_194_304
DIVISOR_SEARCH_STEPS = 24
TARGET_TRANSFORMED_STDDEV = 1.0
ELEVATION_BINS = np.linspace(-8, 8, 257)
CRITIC_INPUT_BINS = np.linspace(-16, 16, 513)
PATCH_STD_BINS = np.geomspace(1e-8, 1e3, 141)
DOWNSAMPLED_PATCH_STD_BINS = np.concatenate(([0.0], PATCH_STD_BINS))
STD_RATIO_BINS = np.linspace(0, 1, 101)
RESIDUAL_BINS = np.concatenate(
    (-np.geomspace(1e3, 1e-8, 140), [0.0], np.geomspace(1e-8, 1e3, 140))
)


@dataclass
class Moments:
    count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    m2: float = 0.0

    @property
    def stddev(self) -> float | None:
        return math.sqrt(max(0.0, self.m2 / self.count)) if self.count else None

    def update(self, values: torch.Tensor) -> None:
        if not values.numel():
            return
        variance, mean = torch.var_mean(values.double(), correction=0)
        minimum, maximum = torch.aminmax(values)
        self.merge(Moments(
            values.numel(), minimum.item(), maximum.item(), mean.item(),
            variance.item() * values.numel(),
        ))

    def merge(self, other: Moments) -> None:
        if not other.count:
            return
        if not self.count:
            self.count, self.minimum, self.maximum, self.mean, self.m2 = (
                other.count, other.minimum, other.maximum, other.mean, other.m2
            )
            return
        count = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta * delta * self.count * other.count / count
        self.mean += delta * other.count / count
        self.count = count
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)


@dataclass
class Histogram:
    edges: np.ndarray
    counts: np.ndarray
    below_range: int = 0
    above_range: int = 0

    @classmethod
    def empty(cls, edges: np.ndarray) -> Histogram:
        return cls(edges.copy(), np.zeros(len(edges) - 1, dtype=np.int64))

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().flatten()
        edges = torch.as_tensor(self.edges, device=values.device)
        # Calibration samples can contain 200 million pixels; bound the index buffers.
        for chunk in values.split(HISTOGRAM_CHUNK_VALUES):
            chunk = chunk.double()
            indices = (torch.bucketize(chunk, edges, right=True) - 1).clamp(0, len(self.counts) - 1)
            self.counts += torch.bincount(indices, minlength=len(self.counts)).cpu().numpy()
            self.below_range += int((chunk < edges[0]).sum().item())
            self.above_range += int((chunk > edges[-1]).sum().item())

    def merge(self, other: Histogram) -> None:
        if not np.array_equal(self.edges, other.edges):
            raise ValueError("Cannot merge histograms with different bin edges")
        self.counts += other.counts
        self.below_range += other.below_range
        self.above_range += other.above_range


@dataclass
class Distribution:
    moments: Moments
    histogram: Histogram

    @classmethod
    def empty(cls, edges: np.ndarray) -> Distribution:
        return cls(Moments(), Histogram.empty(edges))

    def update(self, values: torch.Tensor) -> None:
        self.moments.update(values)
        self.histogram.update(values)

    def merge(self, other: Distribution) -> None:
        self.moments.merge(other.moments)
        self.histogram.merge(other.histogram)


@dataclass
class PatchStats:
    patch_count: int = 0
    flat_patch_count: int = 0
    elevation_m: Moments = field(default_factory=Moments)
    elevation: Distribution = field(default_factory=lambda: Distribution.empty(ELEVATION_BINS))
    patch_means: Distribution = field(default_factory=lambda: Distribution.empty(ELEVATION_BINS))
    nonflat_patch_stds: Distribution = field(default_factory=lambda: Distribution.empty(PATCH_STD_BINS))
    downsampled_patch_stds: Distribution = field(default_factory=lambda: Distribution.empty(DOWNSAMPLED_PATCH_STD_BINS))
    nonflat_downsampled_patch_stds: Distribution = field(default_factory=lambda: Distribution.empty(DOWNSAMPLED_PATCH_STD_BINS))
    downsampled_to_original_std_ratios: Distribution = field(default_factory=lambda: Distribution.empty(STD_RATIO_BINS))
    patch_std_relationship: np.ndarray = field(default_factory=lambda: np.zeros(
        (len(PATCH_STD_BINS) - 1, len(DOWNSAMPLED_PATCH_STD_BINS) - 1), dtype=np.int64,
    ))
    source_deviations: Distribution = field(default_factory=lambda: Distribution.empty(RESIDUAL_BINS))
    training_residuals: Distribution = field(default_factory=lambda: Distribution.empty(RESIDUAL_BINS))
    critic_inputs: Distribution = field(default_factory=lambda: Distribution.empty(CRITIC_INPUT_BINS))

    def merge(self, other: PatchStats) -> None:
        self.patch_count += other.patch_count
        self.flat_patch_count += other.flat_patch_count
        self.elevation_m.merge(other.elevation_m)
        self.patch_std_relationship += other.patch_std_relationship
        for name in (
            "elevation", "patch_means", "nonflat_patch_stds",
            "downsampled_patch_stds", "nonflat_downsampled_patch_stds", "downsampled_to_original_std_ratios",
            "source_deviations", "training_residuals", "critic_inputs",
        ):
            getattr(self, name).merge(getattr(other, name))


@dataclass
class PatchMeanAnalysis:
    distribution: Distribution
    pdf: torch.Tensor


@dataclass
class CalibrationStats:
    residual_divisor_estimate: float | None
    patch_deviation_divisor_estimate: float | None
    existing_residual_divisor: float
    existing_patch_deviation_divisor: float
    residual_value_count: int
    patch_deviation_value_count: int
    maximum_absolute_residual: float
    existing_normalized_residuals: Distribution | None
    candidate_normalized_residuals: Distribution | None
    candidate_maximum_to_stddev_ratio: float | None


@dataclass
class SampleStats:
    sample_count: int
    patch_means: PatchMeanAnalysis
    patch_ranges: Distribution
    range_percentiles: dict[str, float]
    calibration: CalibrationStats | None
    hyperplanes: dict | None = None


@dataclass
class LevelStats:
    z_level: int
    patch_size: int
    source: str
    dataset: PatchStats = field(default_factory=PatchStats)
    sample: SampleStats | None = None


@dataclass
class AnalysisResults:
    metadata: dict
    levels: list[LevelStats]
    physical_total: PatchStats
    z10_source: PatchStats | None
    normalization_estimate_m: Moments | None


def fit_patch_mean_pdf(
    patch_means: torch.Tensor, *, grid_size: int = DEFAULT_GRID_SIZE,
) -> torch.Tensor:
    """Return a 2xN tensor containing a Gaussian-smoothed empirical PDF."""
    samples = patch_means.detach().flatten()
    sample_count = samples.numel()
    if not sample_count or grid_size < 2:
        raise ValueError("PDF fitting needs at least one sample and two grid points")
    stddev = samples.std(correction=0)
    bandwidth = torch.where(
        stddev > 0, stddev * sample_count ** (-0.2), torch.ones_like(stddev),
    )
    minimum, maximum = torch.aminmax(samples)
    minimum = minimum - 4.0 * bandwidth
    maximum = maximum + 4.0 * bandwidth
    grid_step = (maximum - minimum) / grid_size
    grid = minimum + (
        torch.arange(grid_size, device=samples.device, dtype=samples.dtype) + 0.5
    ) * grid_step
    bin_indices = ((samples - minimum) / grid_step).long().clamp(0, grid_size - 1)
    counts = torch.bincount(bin_indices, minlength=grid_size).to(samples.dtype)
    density = counts / (sample_count * grid_step)
    kernel_radius = max(1, int(torch.ceil(4.0 * bandwidth / grid_step).item()))
    kernel_positions = torch.arange(
        -kernel_radius, kernel_radius + 1, device=samples.device, dtype=samples.dtype,
    ) * grid_step
    kernel = torch.exp(-0.5 * (kernel_positions / bandwidth).square())
    kernel /= kernel.sum()
    density = F.conv1d(
        density.view(1, 1, -1), kernel.view(1, 1, -1), padding=kernel_radius,
    ).flatten()
    density /= density.sum() * grid_step
    return torch.stack((grid, density))


def evaluate_patch_mean_pdf(pdf: torch.Tensor, patch_means: torch.Tensor) -> torch.Tensor:
    """Interpolate PDF values, extending the endpoint densities as open tails."""
    grid, density = pdf
    grid_step = grid[1] - grid[0]
    positions = ((patch_means - grid[0]) / grid_step).clamp(0, grid.numel() - 1)
    lower_indices = positions.floor().long().clamp(0, grid.numel() - 2)
    upper_indices = lower_indices + 1
    interpolation = positions - lower_indices
    return density[lower_indices] * (1.0 - interpolation) + density[upper_indices] * interpolation


def evaluate_patch_pdf(pdf: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
    """Evaluate p(mean(patch)) for BCPP normalized-elevation patches."""
    return evaluate_patch_mean_pdf(pdf, patches.mean(dim=(-2, -1)))


def save_patch_mean_pdf(pdf: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pdf.cpu(), path)


def load_patch_mean_pdf(path: Path, *, device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.load(path, map_location=device, weights_only=True)


def sample_elevation_values(
    base_dir: Path | str, *, sample_count: int = DEFAULT_SAMPLE_COUNT, seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Sample one raw-meter pixel from each of distinct randomly selected z10 patches."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    size = PATCH_SIZES[SYNTHETIC_SOURCE_Z_LEVEL]
    paths = _discover_shards(base_dir, SYNTHETIC_SOURCE_Z_LEVEL, size)
    counts = np.array([_shard_patch_count(path, size) for path in paths], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    if sample_count > offsets[-1]:
        raise ValueError(f"Requested {sample_count:,} patches but z10 contains only {offsets[-1]:,}")
    rng = np.random.default_rng(seed)
    sample_ids = rng.choice(int(offsets[-1]), size=sample_count, replace=False)
    pixel_ids = rng.integers(0, size * size, size=sample_count)
    shard_ids = np.searchsorted(offsets, sample_ids, side="right") - 1
    values = np.empty(sample_count, dtype=np.float32)
    for index in np.unique(shard_ids):
        positions = np.nonzero(shard_ids == index)[0]
        shard = np.memmap(paths[int(index)], dtype=np.float32, mode="r").reshape(-1, size * size)
        values[positions] = shard[sample_ids[positions] - offsets[index], pixel_ids[positions]]
    return values


def compute_normalization(
    base_dir: Path | str, *, sample_count: int = DEFAULT_SAMPLE_COUNT, seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    values = sample_elevation_values(base_dir, sample_count=sample_count, seed=seed)
    mean_m = float(np.mean(values, dtype=np.float64))
    std_m = float(np.std(values, dtype=np.float64))
    if std_m <= 0:
        raise ValueError("Sampled elevation values have zero standard deviation")
    return mean_m, std_m


def _shard_patch_count(path: Path, patch_size: int) -> int:
    patch_bytes = patch_size * patch_size * 4
    if path.stat().st_size % patch_bytes:
        raise ValueError(f"Shard contains a partial patch: {path}")
    return path.stat().st_size // patch_bytes


def _iter_raw_patch_batches(
    shard_paths: Iterable[Path], patch_size: int, batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[torch.Tensor]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for path in shard_paths:
        _shard_patch_count(path, patch_size)
        with path.open("rb") as shard_file:
            while True:
                values = np.fromfile(shard_file, dtype=np.float32, count=batch_size * patch_size**2)
                if not values.size:
                    break
                yield torch.from_numpy(values).reshape(-1, 1, patch_size, patch_size)


def _downsample_patches(patches: torch.Tensor) -> torch.Tensor:
    if patches.shape[-1] % 2:
        return patches.mean(dim=(2, 3), keepdim=True)
    return F.avg_pool2d(patches, 2)


def _pooled_upsample(patches: torch.Tensor) -> torch.Tensor:
    return F.interpolate(_downsample_patches(patches), size=patches.shape[-2:], mode="nearest")


def _upscale_deltas(
    real_patches: torch.Tensor, *, source_patches: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return packed target-minus-pooled-source residuals in training channel order."""
    source = real_patches if source_patches is None else source_patches
    return F.pixel_unshuffle(real_patches - _pooled_upsample(source), 2)


def _update_patch_stats(
    stats: PatchStats, patches: torch.Tensor, *, z_level: int,
    source_patches: torch.Tensor | None = None,
    raw_patches: torch.Tensor | None = None,
) -> None:
    stats.patch_count += len(patches)
    stats.elevation_m.update(denormalize_elevation(patches) if raw_patches is None else raw_patches)
    stats.elevation.update(patches)
    stats.patch_means.update(patches.mean(dim=(1, 2, 3)))
    nonflat = patches.flatten(1).amax(1) != patches.flatten(1).amin(1)
    stats.flat_patch_count += int((~nonflat).sum().item())
    original_stds = patches.double().std(dim=(1, 2, 3), correction=0)
    downsampled_stds = _downsample_patches(patches.double()).std(dim=(1, 2, 3), correction=0)
    stats.downsampled_patch_stds.update(downsampled_stds)
    varied = patches[nonflat]
    if len(varied):
        original_stds, downsampled_stds = original_stds[nonflat], downsampled_stds[nonflat]
        stats.nonflat_patch_stds.update(original_stds)
        stats.nonflat_downsampled_patch_stds.update(downsampled_stds)
        stats.downsampled_to_original_std_ratios.update(downsampled_stds / original_stds)
        original_bins = (torch.bucketize(
            original_stds, torch.as_tensor(PATCH_STD_BINS, device=patches.device), right=True,
        ) - 1).clamp(0, stats.patch_std_relationship.shape[0] - 1)
        downsampled_bins = (torch.bucketize(
            downsampled_stds, torch.as_tensor(DOWNSAMPLED_PATCH_STD_BINS, device=patches.device), right=True,
        ) - 1).clamp(0, stats.patch_std_relationship.shape[1] - 1)
        indices = original_bins * stats.patch_std_relationship.shape[1] + downsampled_bins
        stats.patch_std_relationship += torch.bincount(
            indices, minlength=stats.patch_std_relationship.size,
        ).reshape(stats.patch_std_relationship.shape).cpu().numpy()
    source = patches if source_patches is None else source_patches
    stats.source_deviations.update(source - source.mean(dim=(1, 2, 3), keepdim=True))
    stats.training_residuals.update(patches - _pooled_upsample(source))
    if z_level:
        critic_inputs, _ = normalize_patch_deviations(patches, z_level)
        stats.critic_inputs.update(critic_inputs)


@torch.inference_mode()
def analyze_patch_batches(
    batches: Iterable[torch.Tensor], *, z_level: int, patch_size: int,
    source_batches: Iterable[torch.Tensor] | None = None,
) -> LevelStats:
    """Analyze normalized B1HW batches without fitting PDFs or writing artifacts."""
    stats = LevelStats(z_level, patch_size, "normalized batches")
    sources = iter(source_batches) if source_batches is not None else None
    for patches in batches:
        source = next(sources, None) if sources is not None else None
        if sources is not None and source is None:
            raise ValueError("Source and target batch counts differ")
        if source is not None and source.shape != patches.shape:
            raise ValueError("Source and target batches must have the same shape")
        _update_patch_stats(stats.dataset, patches, z_level=z_level, source_patches=source)
    if sources is not None and next(sources, None) is not None:
        raise ValueError("Source and target batch counts differ")
    return stats


def _sample_distribution(values: torch.Tensor) -> Distribution:
    moments = Moments()
    moments.update(values)
    if moments.minimum == moments.maximum:
        radius = max(0.5, abs(moments.minimum) * 1e-6)
        edges = np.linspace(moments.minimum - radius, moments.maximum + radius, 257)
    else:
        width = 3.49 * moments.stddev / moments.count ** (1 / 3)
        bins = min(4096, max(1, math.ceil((moments.maximum - moments.minimum) / width)))
        edges = np.linspace(moments.minimum, moments.maximum, bins + 1)
    histogram = Histogram.empty(edges)
    histogram.update(values)
    return Distribution(moments, histogram)


@torch.inference_mode()
def analyze_patch_means(
    patch_means: torch.Tensor, *, grid_size: int = DEFAULT_GRID_SIZE,
) -> PatchMeanAnalysis:
    """Fit already-normalized means; reusable for generated input-map crops."""
    if not patch_means.numel():
        raise ValueError("Patch-mean analysis needs at least one sample")
    return PatchMeanAnalysis(
        _sample_distribution(patch_means), fit_patch_mean_pdf(patch_means, grid_size=grid_size).cpu(),
    )


def _transformed_stddev(values: torch.Tensor, divisor: float) -> float:
    return torch.asinh(values / divisor).std(correction=0).item()


def _find_divisor(values: torch.Tensor) -> float | None:
    if not values.numel():
        return None
    initial = values.std(correction=0).item()
    if initial <= 0:
        return None
    lower = upper = initial
    # A finite bracket also handles degenerate populations without an endless search.
    for _ in range(128):
        if _transformed_stddev(values, lower) >= TARGET_TRANSFORMED_STDDEV:
            break
        upper, lower = lower, lower / 2
    else:
        return None
    for _ in range(128):
        if _transformed_stddev(values, upper) <= TARGET_TRANSFORMED_STDDEV:
            break
        lower, upper = upper, upper * 2
    else:
        return None
    for _ in range(DIVISOR_SEARCH_STEPS):
        divisor = (lower + upper) / 2
        if _transformed_stddev(values, divisor) < TARGET_TRANSFORMED_STDDEV:
            upper = divisor
        else:
            lower = divisor
    return (lower + upper) / 2


def evaluate_patch_hyperplanes(patches: torch.Tensor, hyperplanes: dict) -> torch.Tensor:
    """Evaluate exported probes on universally normalized B1HW patches.

    Load with torch.load(path, weights_only=True). Raw meters must first be
    normalized using the export's elevation_mean_m and elevation_std_m.
    For each patch, x = flatten(asinh((patch - mean(patch)) / divisor)); then
    scores = (x @ directions.T - projection_means) / projection_stds.
    This returns [batch, hyperplane_count] and retains gradients for later losses.
    Calibration is fixed, not recomputed from the evaluation batch.
    """
    divisor = hyperplanes["patch_deviation_divisor"]
    deviations = patches - patches.mean(dim=(2, 3), keepdim=True)
    inputs = torch.asinh(deviations / divisor).flatten(1)
    directions = hyperplanes["directions"].to(inputs)
    means = hyperplanes["projection_means"].to(inputs)
    stds = hyperplanes["projection_stds"].to(inputs)
    return (inputs @ directions.T - means) / stds


@torch.inference_mode()
def fit_patch_hyperplanes(
    patches: torch.Tensor, z_level: int, *, count: int = DEFAULT_HYPERPLANE_COUNT,
    seed: int = DEFAULT_SEED, batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """Calibrate random projections of already-normalized, unweighted targets.

    z0 fits its own full-resolution asinh divisor; other levels retain the
    critic's existing divisor. Export tensors are on CPU and use float32,
    while projection moments are accumulated in float64 with parallel variance
    updates. Only a batch of transformed patches and projections is held at once.
    """
    if count <= 0 or batch_size <= 0:
        raise ValueError("Hyperplane count and batch size must be positive")
    if len(patches) < 2:
        raise ValueError(f"z{z_level}: hyperplane fitting needs at least two patches")
    flattened = patches.flatten(1)
    if not torch.any(flattened.amax(1) != flattened.amin(1)).item():
        raise ValueError(f"z{z_level}: hyperplane calibration patches have no spatial variation")
    divisor = UPSCALE_STATS[z_level].patch_deviation_divisor
    if z_level == 0:
        deviations = patches - patches.mean(dim=(2, 3), keepdim=True)
        divisor = _find_divisor(deviations.flatten())
        del deviations
    if divisor is None or not math.isfinite(divisor) or divisor <= 0:
        raise ValueError(f"z{z_level}: cannot fit a positive patch-deviation divisor from this sample")

    # A local CPU RNG makes directions independent of global training/sampling RNGs
    # and repeatable regardless of which other levels are selected for analysis.
    plane_seed = seed + z_level
    rng = torch.Generator(device="cpu").manual_seed(plane_seed)
    pixels = math.prod(patches.shape[1:])
    directions = torch.empty(count, pixels, device=patches.device, dtype=torch.float32)
    pending = torch.arange(count, device=patches.device)
    for _ in range(HYPERPLANE_FIT_ATTEMPTS):
        draws = torch.randn(len(pending), pixels, generator=rng, device="cpu")
        draws /= torch.linalg.vector_norm(draws, dim=1, keepdim=True)
        directions[pending] = draws.to(directions.device)
        means = torch.zeros(count, device=patches.device, dtype=torch.float64)
        m2 = torch.zeros_like(means)
        fitted_count = 0
        for batch in patches.split(batch_size):
            if z_level:
                inputs, _ = normalize_patch_deviations(batch, z_level)
            else:
                inputs = torch.asinh((batch - batch.mean(dim=(2, 3), keepdim=True)) / divisor)
            projections = inputs.flatten(1) @ directions.to(inputs).T
            variance, batch_mean = torch.var_mean(projections.double(), dim=0, correction=0)
            total = fitted_count + len(batch)
            delta = batch_mean - means
            m2 += variance * len(batch) + delta.square() * (fitted_count * len(batch) / total)
            means += delta * (len(batch) / total)
            fitted_count = total
        stds = (m2 / fitted_count).sqrt()
        # Check the actual exported dtype too: zero scales cannot produce unit std.
        usable = torch.isfinite(means.float()) & torch.isfinite(stds.float()) & (stds.float() > 0)
        pending = torch.nonzero(~usable).flatten()
        if not len(pending):
            break
    else:
        raise ValueError(
            f"z{z_level}: cannot fit {count} nonzero-variance hyperplanes after "
            f"{HYPERPLANE_FIT_ATTEMPTS} attempts; calibration patches may have no spatial variation"
        )

    hyperplanes = {
        "format_version": 1,
        "z_level": z_level,
        "patch_shape": list(patches.shape[1:]),
        "hyperplane_count": count,
        "directions": directions.cpu(),
        "projection_means": means.float().cpu(),
        "projection_stds": stds.float().cpu(),
        "preprocessing": "asinh_patch_deviations",
        "input_units": "universal_normalized_elevation",
        "elevation_mean_m": ELEVATION_MEAN_M,
        "elevation_std_m": ELEVATION_STD_M,
        "patch_deviation_divisor": divisor,
        "divisor_source": "fitted_full_resolution_sample" if z_level == 0 else "existing_upscale_stats",
        "seed": seed,
        "direction_seed": plane_seed,
        "sample_count": fitted_count,
        "sampling": "first N patches in sorted shard order; unweighted; flat patches included",
    }
    score_means = (means - means.float().double()) / stds.float().double()
    score_stds = stds / stds.float().double()
    print(
        f"  z{z_level} hyperplanes: {count}; fit patches: {fitted_count:,}; divisor: {divisor:.9g}; "
        f"normalized mean max abs: {score_means.abs().max().item():.3g}; "
        f"std range: {score_stds.min().item():.6g}-{score_stds.max().item():.6g}",
        flush=True,
    )
    return hyperplanes


def save_patch_hyperplanes(hyperplanes: dict, path: Path) -> None:
    """Save CPU tensors and primitive metadata for weights-only loading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(hyperplanes, path)


@torch.inference_mode()
def _analyze_sample(
    patches: torch.Tensor, z_level: int, *, source_patches: torch.Tensor | None = None,
) -> SampleStats:
    means = analyze_patch_means(patches.mean(dim=(1, 2, 3)))
    ranges = patches.flatten(1).amax(1) - patches.flatten(1).amin(1)
    quantiles = torch.quantile(ranges, torch.tensor((0.5, 0.75, 0.9, 0.95, 0.99), device=patches.device))
    calibration = None
    if z_level:
        residuals = _upscale_deltas(patches, source_patches=source_patches).flatten()
        downscaled = F.avg_pool2d(patches, 2)
        centered = downscaled - downscaled.mean(dim=(1, 2, 3), keepdim=True)
        nonflat = downscaled.flatten(1).amax(1) != downscaled.flatten(1).amin(1)
        patch_deviations = centered[nonflat].flatten()
        estimate = _find_divisor(residuals) if torch.any(ranges > 0).item() else None
        patch_deviation_estimate = _find_divisor(patch_deviations)
        current = UPSCALE_STATS[z_level]
        existing = _sample_distribution(torch.asinh(residuals / current.residual_divisor))
        candidate = _sample_distribution(torch.asinh(residuals / estimate)) if estimate else None
        ratio = None
        if candidate and candidate.moments.stddev:
            ratio = max(abs(candidate.moments.minimum), abs(candidate.moments.maximum)) / candidate.moments.stddev
        calibration = CalibrationStats(
            estimate, patch_deviation_estimate, current.residual_divisor, current.patch_deviation_divisor,
            residuals.numel(), patch_deviations.numel(), residuals.abs().max().item(),
            existing, candidate, ratio,
        )
    return SampleStats(
        len(patches), means, _sample_distribution(ranges),
        dict(zip(("50%", "75%", "90%", "95%", "99%"), quantiles.tolist())), calibration,
    )


@torch.inference_mode()
def analyze_patches(
    *, base_dir: Path = DEFAULT_ETOPO_BASE_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR,
    sample_size: int = DEFAULT_SAMPLE_SIZE, batch_size: int = DEFAULT_BATCH_SIZE,
    normalization_sample_count: int = DEFAULT_SAMPLE_COUNT, seed: int = DEFAULT_SEED,
    hyperplane_count: int = DEFAULT_HYPERPLANE_COUNT,
    device: torch.device | str = "cuda", z_levels: Iterable[int] | None = None,
) -> AnalysisResults:
    """Scan all selected physical levels and synthesize z11-z20 from selected z10."""
    if min(sample_size, batch_size, normalization_sample_count) <= 0:
        raise ValueError("Sample sizes and batch size must be positive")
    if hyperplane_count <= 0:
        raise ValueError("Hyperplane count must be positive")
    base_dir, output_dir = Path(base_dir), Path(output_dir)
    available = [z for z in range(11) if (base_dir / f"z{z}").is_dir()]
    selected = available if z_levels is None else sorted(set(z_levels))
    if not selected:
        raise FileNotFoundError(f"No z-level datasets found in {base_dir}")
    if any(z < 0 or z > 10 for z in selected):
        raise ValueError("Select physical z-levels between 0 and 10")
    paths_by_level = {z: _discover_shards(base_dir, z, PATCH_SIZES[z]) for z in selected}
    omitted = [z for z in range(11) if z not in selected]
    print(f"Physical levels: {selected}; omitted: {omitted}", flush=True)
    levels = []
    physical_total = PatchStats()
    z10_source = None
    for z in selected:
        size = PATCH_SIZES[z]
        scales = (1.0, *SYNTHETIC_STD_SCALES) if z == 10 else (1.0,)
        group = [LevelStats(
            z + index, size, "physical shards" if index == 0 else f"z10 deviations x {scale}; source z{z + index - 1}",
        ) for index, scale in enumerate(scales)]
        sample_batches = []
        sampled_count = 0
        print(f"Scanning z{z} ({size}x{size})...", flush=True)
        for batch_index, raw_batch in enumerate(_iter_raw_patch_batches(paths_by_level[z], size, batch_size)):
            device_raw = raw_batch.to(device)
            patches = normalize_elevation(device_raw)
            if sampled_count < sample_size:
                sample = patches[:sample_size - sampled_count].cpu().clone()
                sample_batches.append(sample)
                sampled_count += len(sample)
            source = patches
            for scale, level in zip(scales, group):
                target = patches if scale == 1 else scale_patch_deviations(patches, scale)
                _update_patch_stats(
                    level.dataset, target, z_level=level.z_level, source_patches=source,
                    raw_patches=device_raw if scale == 1 else None,
                )
                source = target
            if (batch_index + 1) % 128 == 0:
                print(f"  scanned {group[0].dataset.patch_count:,} physical patches", flush=True)
        if not sampled_count:
            raise ValueError(f"No patches found for z{z}")
        physical_total.merge(group[0].dataset)
        if z == 10:
            z10_source = group[0].dataset
        sample = torch.cat(sample_batches).to(device)
        del sample_batches
        source_sample = sample
        for scale, level in zip(scales, group):
            target = sample if scale == 1 else scale_patch_deviations(sample, scale)
            level.sample = _analyze_sample(target, level.z_level, source_patches=source_sample)
            level.sample.hyperplanes = fit_patch_hyperplanes(
                target, level.z_level, count=hyperplane_count, seed=seed, batch_size=batch_size,
            )
            print(
                f"  z{level.z_level}: {level.dataset.patch_count:,} patches; "
                f"{level.dataset.flat_patch_count:,} flat; {level.sample.sample_count:,} fit samples",
                flush=True,
            )
            source_sample = target
        levels.extend(group)
        del sample, source_sample, target
    estimate = None
    estimate_count = 0
    if z10_source:
        estimate_count = min(normalization_sample_count, z10_source.patch_count)
        values = sample_elevation_values(base_dir, sample_count=estimate_count, seed=seed)
        estimate = Moments()
        estimate.update(torch.from_numpy(values))
    results = AnalysisResults({
        "base_dir": str(base_dir), "physical_levels": selected, "omitted_physical_levels": omitted,
        "device": str(device), "batch_size": batch_size,
        "sample_size_requested": sample_size, "fit_sampling": "first N patches in sorted shard order",
        "hyperplane_count": hyperplane_count,
        "hyperplane_normalization": "asinh patch deviations; fitted z0 divisor, existing z1-z20 divisors; standardized projections",
        "normalization_sample_count_requested": normalization_sample_count,
        "normalization_sample_count_used": estimate_count, "seed": seed,
        "normalization_sampling": "one random pixel per distinct randomly selected z10 patch",
        "existing_elevation_mean_m": ELEVATION_MEAN_M, "existing_elevation_std_m": ELEVATION_STD_M,
        "normalization_policy": "existing constants; estimates are review-only",
        "population_std": "ddof=0",
        "downsampled_patch_stds": "std(pool(target)); all patches; 2x2 average pooling, or all nine z0 pixels to 1x1",
        "nonflat_downsampled_patch_stds": "std(pool(target)); original non-flat patches only; used for overlaid comparisons",
        "downsampled_to_original_std_ratios": "std(pool(target)) / std(target); original non-flat patches only; zero pooled std included",
        "physical_total_population": "selected physical shards; pixel-weighted elevation and patch-weighted patch metrics",
        "source_deviations": "source - mean(source); all patches; mean over each source patch",
        "critic_inputs": "asinh((target - mean(target)) / patch_deviation_divisor[z]); full-resolution targets, including flat patches; z1-z20 only",
        "training_residuals": "target - upsample(pool(source)); all patches; source is target for physical levels and previous synthetic level otherwise",
        "histogram_edge_policy": "out-of-range values accumulate in edge bins; counts recorded separately",
    }, levels, physical_total, z10_source, estimate)
    output_dir.mkdir(parents=True, exist_ok=True)
    for level in levels:
        save_patch_mean_pdf(level.sample.patch_means.pdf, output_dir / f"z{level.z_level}_patch_mean_pdf.pt")
        save_patch_hyperplanes(level.sample.hyperplanes, output_dir / f"z{level.z_level}_patch_hyperplanes.pt")
    print(f"Wrote patch hyperplane exports to {output_dir}", flush=True)
    write_analysis_report(results, output_dir)
    _print_constants(results)
    return results


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _draw_distribution(
    axis, distribution: Distribution, *, label: str, color: str = "#206e82", percent: bool = False,
    log_scale: bool = False, positive: bool = False,
) -> None:
    histogram = distribution.histogram
    count = histogram.counts.sum()
    if not count:
        axis.text(0.5, 0.5, "No observations", ha="center", va="center", transform=axis.transAxes)
        return
    occupied = np.flatnonzero(histogram.counts)
    start, stop = occupied[0], occupied[-1] + 1
    edges = histogram.edges[start:stop + 1]
    counts = histogram.counts[start:stop]
    # Log-spaced bins near zero have tiny widths; show their mass, not a density spike.
    heights = 100 * counts / count if percent else counts / (count * np.diff(edges))
    if log_scale:
        heights = np.where(counts > 0, heights, np.nan)
        if positive:
            omitted = counts[edges[:-1] <= 0].sum()
            heights = np.where(edges[:-1] > 0, heights, np.nan)
            if omitted:
                axis.text(0.03, 0.03, f"{label}: {omitted:,} observations in bins touching zero omitted",
                          transform=axis.transAxes, fontsize=7)
    axis.stairs(heights, edges, baseline=None if log_scale else 0,
                alpha=0.65, color=color, label=label)
    axis.set_ylabel("Observations per bin (%)" if percent else "Density")
    axis.grid(alpha=0.2)


def _set_distribution_scale(axis, distribution: Distribution, xscale: str) -> None:
    """Use occupied bins from this population, while keeping shared bins for aggregation."""
    histogram = distribution.histogram
    occupied = np.flatnonzero(histogram.counts)
    if not len(occupied):
        axis.set_xscale(xscale)
        if xscale != "linear":
            axis.set_yscale("log")
            axis.set_ylim(0.1, 100)
        return
    low, high = histogram.edges[occupied[0]], histogram.edges[occupied[-1] + 1]
    if xscale == "log":
        positive = occupied[histogram.edges[occupied] > 0]
        if not len(positive):
            axis.set(xscale="log", yscale="log", xlim=(1e-8, 1), ylim=(0.1, 100))
            axis.text(0.5, 0.5, "No positive bins", transform=axis.transAxes, ha="center")
            return
        low = histogram.edges[positive[0]]
    if xscale == "symlog":
        extent = max(abs(low), abs(high))
        linthresh = max(distribution.moments.stddev / 10, extent * 1e-4)
        axis.set_xscale("symlog", linthresh=linthresh)
        axis.set_xlim(low, high)
        axis.set_xticks([value for value in axis.get_xticks() if value == 0 or abs(value) >= linthresh])
    else:
        axis.set_xscale(xscale)
    axis.set_xlim(low, high)
    if xscale != "linear":
        axis.set_yscale("log")


def write_patch_mean_chart(axis, analysis: PatchMeanAnalysis, *, title: str) -> None:
    """Draw one empirical histogram and smoothed PDF using normalized-elevation means."""
    _draw_distribution(axis, analysis.distribution, label="Empirical histogram")
    grid, density = analysis.pdf.numpy()
    axis.plot(grid, density, color="#b34f43", linewidth=1.6, label="Gaussian-smoothed PDF")
    axis.axvline(analysis.distribution.moments.mean, color="#43835d", linestyle="--", label="Mean")
    axis.set(title=title, xlabel="Mean normalized elevation")
    axis.legend()


def save_patch_mean_chart(analysis: PatchMeanAnalysis, path: Path, *, title: str) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(10, 6))
    write_patch_mean_chart(axis, analysis, title=title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_patch_std_comparison(axis, stats: PatchStats, *, log_scale: bool = True) -> None:
    """Compare the same original non-flat population before and after pooling."""
    for distribution, label, color in (
        (stats.nonflat_patch_stds, "Original", "#206e82"),
        (stats.nonflat_downsampled_patch_stds, "Downsampled", "#b34f43"),
    ):
        _draw_distribution(axis, distribution, label=label, color=color, percent=True,
                           log_scale=log_scale, positive=True)
    _set_distribution_scale(axis, stats.nonflat_patch_stds, "log" if log_scale else "linear")
    bounds = []
    for distribution in (stats.nonflat_patch_stds, stats.nonflat_downsampled_patch_stds):
        histogram = distribution.histogram
        occupied = np.flatnonzero(histogram.counts)
        if log_scale:
            occupied = occupied[histogram.edges[occupied] > 0]
        if len(occupied):
            bounds.append((histogram.edges[occupied[0]], histogram.edges[occupied[-1] + 1]))
    if bounds:
        axis.set_xlim(min(low for low, _ in bounds), max(high for _, high in bounds))
    axis.set(title="Original and downsampled patch std", xlabel="Std in normalized elevation")
    axis.legend(fontsize=8)


def _draw_std_relationship(axis, stats: PatchStats, *, log_scale: bool) -> None:
    from matplotlib.colors import LogNorm, Normalize
    counts = stats.patch_std_relationship.copy()
    if log_scale:
        omitted = counts[:, 0].sum()
        counts[:, 0] = 0
        if omitted:
            axis.text(0.03, 0.03, f"{omitted:,} patches in bins touching zero omitted",
                      transform=axis.transAxes, fontsize=7)
    occupied = np.argwhere(counts)
    if len(occupied):
        first, last = occupied.min(axis=0), occupied.max(axis=0) + 1
        x = PATCH_STD_BINS[first[0]:last[0] + 1]
        y = DOWNSAMPLED_PATCH_STD_BINS[first[1]:last[1] + 1]
        values = counts[first[0]:last[0], first[1]:last[1]].T
        norm = LogNorm(vmin=1, vmax=max(2, values.max())) if log_scale else Normalize(vmin=0, vmax=values.max())
        mesh = axis.pcolormesh(x, y, np.ma.masked_equal(values, 0), norm=norm, cmap="viridis", rasterized=True)
        axis.figure.colorbar(mesh, ax=axis, label="Patches per bin")
        axis.plot(x, x, "--", color="#b34f43")
        axis.set(xscale="log" if log_scale else "linear", yscale="log" if log_scale else "linear",
                 xlim=(x[0], x[-1]), ylim=(y[0], max(y[-1], x[-1])))
    else:
        axis.text(0.5, 0.5, "No non-flat patches in plotted bins", transform=axis.transAxes, ha="center")
        if log_scale:
            axis.set(xscale="log", yscale="log", xlim=(1e-8, 1), ylim=(1e-8, 1))
    axis.set(title="Original vs downsampled std (non-flat)", xlabel="Original std", ylabel="Downsampled std")


def _format(value) -> str:
    return "N/A" if value is None else f"{value:.6g}"


def _table_page(title: str, headers: list[str], rows: list[list[str]], notes: str):
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(15, 8.5))
    axis.axis("off")
    figure.text(0.035, 0.94, title, fontsize=19, weight="bold")
    figure.text(0.035, 0.86, notes, fontsize=9, va="top")
    first_column_width = max(
        1 / len(headers), min(0.32, max(len(row[0]) for row in [headers, *rows]) * 0.008),
    )
    other_column_width = (1 - first_column_width) / (len(headers) - 1)
    table = axis.table(
        cellText=rows, colLabels=headers, cellLoc="right", colLoc="right",
        colWidths=[first_column_width, *[other_column_width] * (len(headers) - 1)],
        bbox=[0, 0.06, 1, 0.7],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d5da")
        cell.set_facecolor("#e5eff1" if row == 0 else ("#f5f7f8" if row % 2 == 0 else "white"))
    return figure


def write_level_charts(level: LevelStats):
    """One z-level figure, with adjacent linear/log views of each applicable chart."""
    plt = _pyplot()
    stats, sample = level.dataset, level.sample
    charts = ["elevation", "means", "source", "std", "ranges"]
    if level.z_level:
        charts += ["critic", "training", "retention", "relationship", "calibration"]
    figure, axes = plt.subplots(math.ceil(len(charts) / 2), 4,
                                figsize=(24, 4 * math.ceil(len(charts) / 2)), squeeze=False)
    for index, chart in enumerate(charts):
        for log_scale in (False, True):
            axis = axes.flat[2 * index + int(log_scale)]
            positive = chart in ("std", "ranges", "retention")
            distribution = None
            if chart == "std" and level.z_level:
                write_patch_std_comparison(axis, stats, log_scale=log_scale)
            elif chart == "relationship":
                _draw_std_relationship(axis, stats, log_scale=log_scale)
            else:
                distribution, title, xlabel = {
                    "elevation": (stats.elevation, "Target elevations (full scan)", "Normalized elevation"),
                    "means": (sample.patch_means.distribution, "Target patch means (sampled)", "Mean normalized elevation"),
                    "source": (stats.source_deviations, "Source minus source patch mean (full scan)", "Normalized elevation deviation"),
                    "critic": (stats.critic_inputs, "Asinh critic inputs (full scan)", "asinh((target - mean(target)) / patch_deviation_divisor)"),
                    "std": (stats.nonflat_patch_stds, "Non-flat target patch std (full scan)", "Std in normalized elevation"),
                    "ranges": (sample.patch_ranges, "Target patch ranges (sampled)", "max(patch) - min(patch)"),
                    "training": (stats.training_residuals, "Training residuals (full scan)", "target - upsample(pool(source))"),
                    "retention": (stats.downsampled_to_original_std_ratios, "Std retained after downsampling (non-flat)", "Downsampled std / original std"),
                    "calibration": (sample.calibration.existing_normalized_residuals if sample.calibration else None,
                                    "Asinh training residuals (sampled)", "asinh(residual / divisor)"),
                }[chart]
                _draw_distribution(axis, distribution, label="Existing divisor" if chart == "calibration" else "Observed",
                                   percent=chart not in ("means", "ranges", "calibration"),
                                   log_scale=log_scale, positive=positive)
                if chart == "means":
                    grid, density = sample.patch_means.pdf.numpy()
                    axis.plot(grid, np.where(density > 0, density, np.nan) if log_scale else density,
                              color="#b34f43", label="Smoothed PDF")
                elif chart == "ranges":
                    for percentile, value in sample.range_percentiles.items():
                        if not log_scale or value > 0:
                            axis.axvline(value, linestyle=":", label=f"{percentile}: {value:.4g}")
                elif chart == "calibration" and sample.calibration.candidate_normalized_residuals:
                    _draw_distribution(axis, sample.calibration.candidate_normalized_residuals,
                                       label="Candidate divisor (review)", color="#b34f43", log_scale=log_scale)
                _set_distribution_scale(axis, distribution, ("log" if positive else "symlog") if log_scale else "linear")
                if chart == "means":
                    low, high = axis.get_xlim()
                    axis.set_xlim(min(low, grid[0]), max(high, grid[-1]))
                elif chart == "calibration" and sample.calibration.candidate_normalized_residuals:
                    low, high = axis.get_xlim()
                    _set_distribution_scale(axis, sample.calibration.candidate_normalized_residuals,
                                            "symlog" if log_scale else "linear")
                    candidate_low, candidate_high = axis.get_xlim()
                    axis.set_xlim(min(low, candidate_low), max(high, candidate_high))
                axis.set(title=title, xlabel=xlabel)
                if distribution.moments.count:
                    axis.legend(fontsize=7)
            axis.set_title(axis.get_title() + (" — log" if log_scale else " — linear"), fontsize=10)
            axis.tick_params(labelsize=8)
    for axis in list(axes.flat)[2 * len(charts):]:
        axis.set_visible(False)
    source = f"z{level.z_level - 1}" if level.z_level > SYNTHETIC_SOURCE_Z_LEVEL else "target itself"
    figure.suptitle(
        f"z{level.z_level}: {level.patch_size}x{level.patch_size}; {stats.patch_count:,} patches "
        f"({stats.flat_patch_count:,} flat); source: {source}\n"
        "Normalized elevation; full-scan edge bins include out-of-range values. "
        "Log views omit empty frequency bins; signed axes use symlog.", fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def write_analysis_report(results: AnalysisResults, output_dir: Path) -> None:
    """Write exactly one chart PNG per selected level and a PDF containing those pages."""
    from matplotlib.backends.backend_pdf import PdfPages
    plt = _pyplot()
    output_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_dir / "patch_analysis.pdf") as pdf:
        def save(figure, name):
            pdf.savefig(figure)
            plt.close(figure)

        summaries = [("physical_dataset", "Pooled physical z0-z10", results.physical_total)]
        if results.z10_source is not None:
            summaries.append(("z10_source_dataset", "z10 source dataset (full scan)", results.z10_source))
        rows = []
        for _, label, stats in summaries:
            for units, moments in (("meters", stats.elevation_m), ("normalized", stats.elevation.moments)):
                rows.append([label, units, f"{stats.patch_count:,}", f"{moments.count:,}", *[
                    _format(value) for value in (moments.minimum, moments.mean, moments.stddev, moments.maximum)
                ]])
        estimate = results.normalization_estimate_m
        if estimate:
            rows.append(["z10 random-pixel estimate", "meters", f"{estimate.count:,}", f"{estimate.count:,}", *[
                _format(value) for value in (estimate.minimum, estimate.mean, estimate.stddev, estimate.maximum)
            ]])
        metadata = results.metadata
        notes = (
            f"Source: {metadata['base_dir']}\n"
            f"Existing elevation mean/std (m): {ELEVATION_MEAN_M:.9f} / {ELEVATION_STD_M:.9f}. Estimates are review-only.\n"
            f"Physical levels: {metadata['physical_levels']}; omitted: {metadata['omitted_physical_levels']}. "
            f"Seed: {metadata['seed']}; fit sample limit: {metadata['sample_size_requested']:,} (first N).\n"
            "Population std (ddof=0). Pooled totals exclude synthetic levels and describe stored multiscale patches, not Earth surface area."
        )
        save(_table_page("Whole-dataset elevation statistics", [
            "Population", "Units", "Patches", "Pixels / samples", "Min", "Mean", "Std", "Max",
        ], rows, notes), "dataset_summary")
        for name, label, stats in summaries:
            metrics = (
                ("elevation", "Elevation (pixels)"), ("patch_means", "Patch means (all patches)"),
                ("nonflat_patch_stds", "Patch std (non-flat patches)"),
                ("downsampled_patch_stds", "Downsampled patch std (all patches)"),
                ("downsampled_to_original_std_ratios", "Downsampled / original std (non-flat)"),
                ("source_deviations", "Source minus patch mean (all patches)"),
                ("training_residuals", "Training residuals (all patches)"),
            )
            rows = []
            for attr, title in metrics:
                moments = getattr(stats, attr).moments
                rows.append([title, f"{moments.count:,}", *[_format(value) for value in (
                    moments.minimum, moments.mean, moments.stddev, moments.maximum,
                )]])
            save(_table_page(f"{label}: full population statistics", [
                "Metric (normalized elevation; ratios unitless)", "Observations", "Min", "Mean", "Std", "Max",
            ], rows, f"Patches: {stats.patch_count:,}; flat: {stats.flat_patch_count:,}. "
                "Each metric is weighted by its observation count.\n"
                "Source deviation = source - mean(source); Train = target - upsample(pool(source))."),
                 f"{name}_metrics")
        levels = results.levels
        for start in range(0, len(levels), 11):
            group = levels[start:start + 11]
            labels = [f"z{level.z_level}" for level in group]
            for units, attr in (("normalized elevation", "elevation"), ("meters", "elevation_m")):
                rows = []
                for label, level in zip(labels, group):
                    metric = getattr(level.dataset, attr)
                    moments = metric.moments if isinstance(metric, Distribution) else metric
                    rows.append([label, f"{level.patch_size}x{level.patch_size}", f"{level.dataset.patch_count:,}",
                                 f"{level.dataset.flat_patch_count:,}", *[_format(value) for value in (
                                     moments.minimum, moments.mean, moments.stddev, moments.maximum,
                                 )]])
                save(_table_page(f"Per-level elevation statistics ({units})", [
                    "Level", "Patch", "Patches", "Flat", "Min", "Mean", "Std", "Max",
                ], rows, "Full scans include flat patches. z11-z20 are scaled z10 copies; they do not enter physical totals."),
                     f"level_elevation_{attr}_{start}")
            rows = []
            for label, level in zip(labels, group):
                stats = level.dataset
                std = stats.nonflat_patch_stds.moments
                source = stats.source_deviations.moments
                training = stats.training_residuals.moments
                rows.append([label, f"{std.count:,}", *[_format(value) for value in (
                    std.minimum, std.mean, std.maximum, source.minimum,
                    source.maximum, training.minimum, training.maximum,
                )]])
            save(_table_page("Patch variability and residual extrema (normalized elevation)", [
                "Level", "Non-flat patches", "Std min", "Std mean", "Std max", "Source dev min", "Source dev max", "Train min", "Train max",
            ], rows, "Source deviation = source - mean(source); all patches.\n"
                "Train = target - upsample(pool(source)); all patches. Synthetic source is previous level. z0 pools 3x3 to 1x1."),
                 f"level_variability_{start}")
            rows = []
            for label, level in zip(labels, group):
                stats = level.dataset
                pooled = stats.downsampled_patch_stds.moments
                ratio = stats.downsampled_to_original_std_ratios.moments
                rows.append([label, f"{pooled.count:,}", *[_format(value) for value in (
                    pooled.minimum, pooled.mean, pooled.maximum,
                )], f"{ratio.count:,}", *[_format(value) for value in (
                    ratio.minimum, ratio.mean, ratio.maximum,
                )]])
            save(_table_page("Downsampled patch variability and std retention", [
                "Level", "Pooled patches", "Std min", "Std mean", "Std max", "Ratio patches", "Ratio min", "Ratio mean", "Ratio max",
            ], rows, "Population std (ddof=0), in normalized elevation. Pool each target using 2x2 averages; z0 pools 3x3 to 1x1.\n"
                "Ratios are per-patch pooled std / original std, excluding original flat patches; zero pooled std is included."),
                 f"level_downsampling_{start}")
            rows = []
            for label, level in zip(labels, group):
                sample = level.sample
                c = sample.calibration
                rows.append([label, f"{sample.sample_count:,}", *[_format(value) for value in (
                    c.existing_residual_divisor if c else 0.0,
                    c.residual_divisor_estimate if c else None,
                    c.existing_patch_deviation_divisor if c else 0.0,
                    c.patch_deviation_divisor_estimate if c else None,
                    c.candidate_normalized_residuals.moments.stddev if c and c.candidate_normalized_residuals else None,
                    c.candidate_maximum_to_stddev_ratio if c else None,
                )]])
            save(_table_page("Sampled divisor estimates for review", [
                "Level", "Fit patches", "Existing residual", "Estimate residual", "Existing patch dev.", "Estimate patch dev.", "Candidate std", "Max / std",
            ], rows, "Existing constants remain active. Candidate diagnostics use fitted divisors only for review.\n"
                "Patch deviation fits use pooled patches, excluding spatially constant ones; residual fits include flat patches. N/A = no valid fit."),
                 f"calibration_{start}")
        for level in results.levels:
            figure = write_level_charts(level)
            pdf.savefig(figure)
            figure.savefig(output_dir / f"z{level.z_level}_analysis.png", dpi=120)
            plt.close(figure)
    # Remove only the obsolete report files this script used to own.
    obsolete = ["dataset_summary.png", "trends_log.png", "trends_linear.png", "patch_std_comparison_log.png"]
    for population in ("physical_dataset", "z10_source_dataset"):
        obsolete += [f"{population}_{kind}.png" for kind in ("metrics", "histograms", "downsampling")]
    for start in (0, 11):
        obsolete += [f"{kind}_{start}.png" for kind in (
            "level_elevation_elevation", "level_elevation_elevation_m", "level_variability", "level_downsampling", "calibration",
        )]
    for index in (0, 1):
        obsolete += [f"dataset_{kind}_{index}.png" for kind in ("metrics", "histograms")]
    for level in results.levels:
        obsolete += [f"z{level.z_level}_{kind}.png" for kind in (
            "downsampling", "patch_mean_histogram", "patch_value_range_histogram", "upscale_delta_histogram",
            "nonflat_patch_stds_histogram", "reconstruction_residuals_histogram", "training_residuals_histogram",
        )]
    for name in obsolete:
        (output_dir / name).unlink(missing_ok=True)
    print(f"Wrote {output_dir / 'patch_analysis.pdf'} and one PNG per z-level", flush=True)


def _print_constants(results: AnalysisResults) -> None:
    estimate = results.normalization_estimate_m
    print("Candidate constants for review only (existing normalization was used):")
    if estimate:
        print(f"ELEVATION_MEAN_M: float = {estimate.mean:.9f}")
        print(f"ELEVATION_STD_M: float = {estimate.stddev:.9f}")
    else:
        print("Universal normalization estimate unavailable: z10 was not selected")
    print("UPSCALE_STAT_ROWS = [")
    by_level = {level.z_level: level for level in results.levels}
    for z in range(len(UPSCALE_STATS)):
        level = by_level.get(z)
        if level is None:
            stats = UPSCALE_STATS[z]
            row = [getattr(stats, item.name) for item in fields(stats) if item.name != "z_level"]
            note = "existing row; not analyzed"
        else:
            values = level.dataset.elevation.moments
            residuals = level.dataset.training_residuals.moments
            if z == 0:
                # z0 residuals and patch deviations are both patch - mean(patch).
                residual_divisor = patch_divisor = level.sample.hyperplanes["patch_deviation_divisor"]
            else:
                c = level.sample.calibration
                residual_divisor = c.residual_divisor_estimate
                patch_divisor = c.patch_deviation_divisor_estimate
            row = [residual_divisor, patch_divisor,
                   level.dataset.patch_count, values.minimum, values.maximum, residuals.minimum, residuals.maximum]
            note = level.source
        print(f"    {row!r},  # z{z}: {note}")
    print("]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_ETOPO_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--hyperplane-count", type=int, default=DEFAULT_HYPERPLANE_COUNT,
                        help="Number of calibrated random patch projections to export per level")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--normalization-sample-count", type=int, default=DEFAULT_SAMPLE_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--z-levels", type=int, nargs="+")
    analyze_patches(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
