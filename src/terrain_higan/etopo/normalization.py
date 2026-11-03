"""Universal elevation and z(n) upscaler normalization."""
from __future__ import annotations

import numpy as np
import torch

from terrain_higan.constants import (
    ELEVATION_MEAN_M,
    ELEVATION_STD_M,
    GENERATOR_OUTPUT_RANGE_M,
    SYNTHETIC_SOURCE_Z_LEVEL,
    SYNTHETIC_STD_SCALES,
    TERRAIN_STATS,
)

ElevationValues = np.ndarray | torch.Tensor | float


def normalize_elevation(values: ElevationValues) -> ElevationValues:
    """Normalize raw elevation values expressed in meters."""
    mean_m, std_m = _parameters()
    return (values - mean_m) / std_m


def denormalize_elevation(values: ElevationValues) -> ElevationValues:
    """Convert universal normalized elevation values back to raw meters."""
    mean_m, std_m = _parameters()
    return values * std_m + mean_m


def generator_output_clip_range() -> tuple[float, float]:
    lower, upper = GENERATOR_OUTPUT_RANGE_M
    return float(normalize_elevation(lower)), float(normalize_elevation(upper))


def _parameters() -> tuple[float, float]:
    return ELEVATION_MEAN_M, ELEVATION_STD_M


def scale_patch_deviations(patches: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale each normalized patch's std while preserving its mean."""
    patch_means = patches.mean(dim=(1, 2, 3), keepdim=True)
    return patch_means + (patches - patch_means) * scale


def level_elevation_clip_range(z_level: int) -> tuple[float, float]:
    """Return the zoom's dataset pixel bounds in universal normalized units."""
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


def normalize_patch_deviations(
    patches: torch.Tensor,
    z_level: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Asinh-normalize patch deviations and return the original patch means."""
    divisor = TERRAIN_STATS[z_level].patch_deviation_divisor
    patch_means = patches.mean(dim=(2, 3), keepdim=True)
    normalized_patches = torch.asinh((patches - patch_means) / divisor)
    return normalized_patches, patch_means


def apply_sin_cos_filters_at_frequencies(
    values: torch.Tensor,
    frequencies: tuple[float, ...],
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
