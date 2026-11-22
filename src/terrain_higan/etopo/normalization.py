"""Shared z0 elevation normalization and level-specific residual transforms."""
from __future__ import annotations

from terrain_higan.dataset_stats import load_elevation_normalization

import numpy as np
import torch

from terrain_higan.constants import (
    SYNTHETIC_SOURCE_Z_LEVEL,
    TERRAIN_STATS,
)

ElevationValues = np.ndarray | torch.Tensor | float


def normalize_elevation(values: ElevationValues) -> ElevationValues:
    """Normalize raw elevation values expressed in meters."""
    mean_m, std_m = _parameters()
    return (values - mean_m) / std_m


def denormalize_elevation(values: ElevationValues) -> ElevationValues:
    """Convert shared z0-normalized elevation values back to raw meters."""
    mean_m, std_m = _parameters()
    return values * std_m + mean_m


def generator_output_clip_range() -> tuple[float, float]:
    return level_elevation_clip_range(0)


def _parameters() -> tuple[float, float]:
    normalization = load_elevation_normalization()
    return normalization.mean_m, normalization.std_m


def level_elevation_clip_range(z_level: int) -> tuple[float, float]:
    """Return the zoom's dataset pixel bounds in shared z0-normalized units."""
    if not 0 <= z_level < len(TERRAIN_STATS):
        raise ValueError(f"z_level must be in 0..{len(TERRAIN_STATS) - 1}")
    stats = TERRAIN_STATS[z_level]
    return stats.dataset_minimum_value, stats.dataset_maximum_value


def normalize_residuals(
    residuals: torch.Tensor,
    z_level: int,
    *,
    residual_divisor: float | None = None,
) -> torch.Tensor:
    if residual_divisor is None:
        residual_divisor = TERRAIN_STATS[z_level].residual_divisor
    return torch.asinh(residuals / residual_divisor)


def denormalize_residuals(
    residuals: torch.Tensor,
    z_level: int,
    *,
    residual_scale: float | None = None,
) -> torch.Tensor:
    if residual_scale is None:
        residual_scale = TERRAIN_STATS[z_level].residual_divisor
    # return scaled_sinh(residuals, residual_divisor, SinhGradMode.ASYMMETRIC)
    return torch.sinh(residuals) * residual_scale


def fit_asinh_divisor(values, *, chunk_size=8192 * 100):
    """Fit one population divisor; bound temporary GPU storage to one batch."""
    values = values.flatten()
    high = torch.maximum(values.min().abs(), values.max().abs())
    if high.item() == 0:
        raise ValueError("Cannot calibrate a dataset with no spatial variation")
    low = high.new_tensor(torch.finfo(values.dtype).eps)
    for _ in range(48):
        middle = (low + high) / 2
        total, squared_total = values.new_zeros(()), values.new_zeros(())
        for chunk in values.split(chunk_size):
            transformed = torch.asinh(chunk / middle)
            total += transformed.sum()
            squared_total += transformed.square().sum()
        variance = squared_total / values.numel() - (total / values.numel()).square()
        above = variance > 1
        low = torch.where(above, middle, low)
        high = torch.where(above, high, middle)
    return ((low + high) / 2).item()


def asinh_patch_deviations(patches: torch.Tensor, divisor: float | torch.Tensor):
    """Shared critic transform: subtract patch mean, divide by a fixed divisor, asinh."""
    means = patches.mean(dim=(2, 3), keepdim=True)
    return torch.asinh((patches - means) / divisor), means


def normalize_patch_deviations(
    patches: torch.Tensor,
    z_level: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Asinh-normalize patch deviations and return the original patch means."""
    divisor = TERRAIN_STATS[z_level].patch_deviation_divisor
    return asinh_patch_deviations(patches, divisor)


def apply_sin_cos_filters_at_frequencies(
    values: torch.Tensor,
    frequencies: tuple[float | torch.Tensor, ...],
) -> torch.Tensor:
    """Return sin/cos features for each frequency in the supplied order."""
    features = []
    for frequency in frequencies:
        phase = frequency * 2.0 * torch.pi * values
        features.extend((torch.sin(phase), torch.cos(phase)))
    return torch.cat(features, dim=1)

import torch


@torch.no_grad()
def make_normal_knots(
    samples: torch.Tensor,
    num_knots: int,
    z_min: float = -5.0,
    z_max: float = 5.0,
) -> torch.Tensor:
    """
    Build a piecewise-linear mapping from an arbitrary empirical distribution
    to an approximately standard-normal distribution.

    Args:
        samples:
            Tensor containing N samples. May have any shape; it is flattened.
        num_knots:
            Number of interpolation knots.
        z_min:
            Minimum normalized output value.
        z_max:
            Maximum normalized output value.

    Returns:
        knots:
            Tensor of shape [num_knots, 2].

            knots[:, 0] = source-space x values
            knots[:, 1] = corresponding normal-space z values
    """
    if num_knots < 2:
        raise ValueError("num_knots must be >= 2")

    samples = samples.flatten()

    if not samples.is_floating_point():
        samples = samples.float()

    # Uniform spacing in the space the neural network will see.
    z = torch.linspace(
        z_min,
        z_max,
        num_knots,
        device=samples.device,
        dtype=samples.dtype,
    )

    # Convert standard-normal positions to probabilities.
    # ndtr(z) = standard normal CDF.
    p = torch.special.ndtr(z)

    # Find the corresponding empirical source values.
    x = torch.quantile(
        samples,
        p,
        interpolation="linear",
    )

    return torch.stack((x, z), dim=-1)


def normal_from_knots(
    x: torch.Tensor,
    knots: torch.Tensor,
) -> torch.Tensor:
    """
    Map raw values into approximately standard-normal space using
    piecewise-linear interpolation.

    Values outside the knot range are clamped to the endpoint z values.

    Args:
        x:
            Raw input tensor of arbitrary shape.

        knots:
            [S, 2] tensor returned by make_normal_knots().

    Returns:
        Tensor with the same shape as x.
    """
    x_knots = knots[:, 0]
    z_knots = knots[:, 1]

    # Find the upper bounding knot for every x.
    i1 = torch.searchsorted(x_knots, x)

    # Clamp so every point has both a lower and upper knot.
    i1 = i1.clamp(1, x_knots.numel() - 1)
    i0 = i1 - 1

    x0 = x_knots[i0]
    x1 = x_knots[i1]

    z0 = z_knots[i0]
    z1 = z_knots[i1]

    # Linear interpolation.
    #
    # clamp_min handles the rare case where adjacent empirical
    # quantiles have identical values.
    denominator = (x1 - x0).clamp_min(
        torch.finfo(x_knots.dtype).eps
    )

    t = (x - x0) / denominator

    z = z0 + t * (z1 - z0)

    # Saturate values outside the represented empirical range.
    return z.clamp(z_knots[0], z_knots[-1])
