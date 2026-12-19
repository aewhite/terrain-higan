"""Shared z0 elevation normalization and patch transforms."""
from __future__ import annotations

import numpy as np
import torch

from terrain_higan.dataset_stats import load_elevation_normalization

ElevationValues = np.ndarray | torch.Tensor | float


def normalize_elevation(values: ElevationValues) -> ElevationValues:
    """Normalize raw elevation values expressed in meters."""
    mean_m, std_m = _parameters()
    return (values - mean_m) / std_m


def denormalize_elevation(values: ElevationValues) -> ElevationValues:
    """Convert shared z0-normalized elevation values back to raw meters."""
    mean_m, std_m = _parameters()
    return values * std_m + mean_m


def _parameters() -> tuple[float, float]:
    normalization = load_elevation_normalization()
    return normalization.mean_m, normalization.std_m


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
    """Subtract each patch mean, divide by a fixed divisor, and apply asinh."""
    means = patches.mean(dim=(2, 3), keepdim=True)
    return torch.asinh((patches - means) / divisor), means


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
