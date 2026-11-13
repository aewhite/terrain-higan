"""Share elevation-balanced patch selection between ETOPO training projects.

These helpers were extracted from the map-upscaler trainer when the conditional
patch generator needed the same sampling policy. They interpolate the analysis
PDF and use capped inverse-density weights to approximately balance patch means.
Keeping them here avoids importing another project's trainer or the analysis
report script. This is an importable helper module, not a command-line script.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

import torch


def evaluate_patch_mean_pdf(pdf: torch.Tensor, patch_means: torch.Tensor) -> torch.Tensor:
    """Interpolate PDF values, extending the endpoint densities as open tails."""
    grid, density = pdf
    grid_step = (grid[-1] - grid[0]) / (grid.numel() - 1)
    positions = ((patch_means - grid[0]) / grid_step).clamp(0, grid.numel() - 1)
    lower_indices = positions.floor().long().clamp(0, grid.numel() - 2)
    upper_indices = lower_indices + 1
    interpolation = positions - lower_indices
    return density[lower_indices] * (1.0 - interpolation) + density[upper_indices] * interpolation


def select_pdf_weighted_patches(
        candidate_patches: torch.Tensor,
        patch_mean_pdf: torch.Tensor,
        *,
        sample_count: int,
        central_fraction: float,
        cap_stddevs: float,
) -> torch.Tensor:
    with torch.no_grad():
        patch_means = candidate_patches.mean(dim=(1, 2, 3))
    return select_pdf_weighted_values(
        patch_means,
        patch_mean_pdf,
        sample_count=sample_count,
        central_fraction=central_fraction,
        cap_stddevs=cap_stddevs,
    )


@lru_cache(maxsize=32)
def _pdf_quantile_probabilities(
        central_fraction: float,
        device: torch.device,
        dtype: torch.dtype,
) -> torch.Tensor:
    tail_fraction = (1.0 - central_fraction) / 2.0
    return torch.tensor((tail_fraction, 1.0 - tail_fraction), device=device, dtype=dtype)


def select_pdf_weighted_values(
        candidate_values: torch.Tensor,
        patch_mean_pdf: torch.Tensor,
        *,
        sample_count: int,
        central_fraction: float,
        cap_stddevs: float,
) -> torch.Tensor:
    if sample_count > candidate_values.numel():
        raise ValueError(
            f"sample_count {sample_count} exceeds candidate count {candidate_values.numel()}"
        )
    with torch.no_grad():
        pdf_values = evaluate_patch_mean_pdf(patch_mean_pdf, candidate_values)
        inverse_pdf_weights = pdf_values.clamp_min(torch.finfo(pdf_values.dtype).eps).reciprocal()
        quantile_bounds = torch.quantile(
            inverse_pdf_weights,
            _pdf_quantile_probabilities(
                central_fraction, inverse_pdf_weights.device, inverse_pdf_weights.dtype,
            ),
        )
        central_weights = inverse_pdf_weights[
            (inverse_pdf_weights >= quantile_bounds[0])
            & (inverse_pdf_weights <= quantile_bounds[1])
            ]
        inverse_pdf_weight_cap = central_weights.mean() + cap_stddevs * central_weights.std(
            correction=0
        )
        inverse_pdf_weights = inverse_pdf_weights.clamp_max(inverse_pdf_weight_cap)
        indices = torch.multinomial(inverse_pdf_weights, sample_count, replacement=False)
    return indices


class PatchMeanSampler:
    """Sample continuous elevations from analysis-exported bin-center densities.

    Analysis uses equally spaced bins. Each bin receives its saved density mass,
    with a uniform draw within the bin rather than quantizing means to its center.
    """

    def __init__(self, pdf: torch.Tensor) -> None:
        if pdf.ndim != 2 or pdf.shape[0] != 2 or pdf.shape[1] < 2 or not torch.isfinite(pdf).all():
            raise ValueError("Invalid patch-mean PDF artifact")
        grid, density = pdf
        steps = grid[1:] - grid[:-1]
        if not (steps > 0).all() or not torch.allclose(steps, steps.mean().expand_as(steps), rtol=1e-3):
            raise ValueError("Patch-mean PDF needs an increasing uniform grid")
        if (density < 0).any() or density.sum() <= 0:
            raise ValueError("Patch-mean PDF needs nonnegative density and positive mass")
        self.grid = grid
        self.bin_width = steps.mean()
        self.probabilities = density / density.sum()

    def sample(self, count: int) -> torch.Tensor:
        bins = torch.multinomial(self.probabilities, count, replacement=True)
        offsets = torch.rand(count, device=self.grid.device, dtype=self.grid.dtype) - 0.5
        return (self.grid[bins] + offsets * self.bin_width).reshape(-1, 1)


def sample_patches(base_dir: Path, zoom: int, count: int,
                   rng: np.random.Generator) -> np.ndarray:
    shards = sorted((base_dir / f"z{zoom}" / "10x10").glob("shard-*"))
    sizes = []
    for shard in shards:
        size = shard.stat().st_size
        if size % 400:
            raise ValueError(f"Incomplete float32 10x10 patch in {shard}")
        sizes.append(size // 400)
    total = sum(sizes)
    if total < count:
        raise ValueError(f"z{zoom}: requested {count:,} candidates but only {total:,} available")
    indices = np.sort(rng.choice(total, count, replace=False))
    patches = np.empty((count, 10, 10), dtype=np.float32)
    offset = 0
    for shard, size in zip(shards, sizes):
        first, last = np.searchsorted(indices, [offset, offset + size])
        if last > first:
            source = np.memmap(shard, dtype=np.float32, mode="r", shape=(size, 10, 10))
            patches[first:last] = source[indices[first:last] - offset]
        offset += size
    return patches


def balanced_indices(means: np.ndarray, count: int, bins: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Equal quotas over occupied equal-width bins, limited by available samples."""
    if len(means) < count:
        raise ValueError(f"Need {count:,} nonflat patches; found {len(means):,}")
    _, edges = np.histogram(means, bins=bins)
    labels = np.searchsorted(edges[1:-1], means, side="right")
    capacities = np.bincount(labels, minlength=bins)
    quotas = np.zeros(bins, dtype=int)
    remaining = count
    while remaining:
        active = np.flatnonzero(quotas < capacities)
        # Randomize who gets a remainder when count is not divisible by bins.
        rng.shuffle(active)
        increment = max(1, remaining // len(active))
        for index in active:
            take = min(increment, capacities[index] - quotas[index], remaining)
            quotas[index] += take
            remaining -= take
    order = np.argsort(labels, kind="stable")
    boundaries = np.concatenate(([0], np.cumsum(capacities)))
    return np.concatenate([
        rng.choice(order[boundaries[i]:boundaries[i + 1]], quota, replace=False)
        for i, quota in enumerate(quotas) if quota
    ])
