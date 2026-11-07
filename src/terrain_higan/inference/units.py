"""Elevation and horizontal-resolution conversions."""

from terrain_higan.dataset_stats import load_elevation_normalization

import numpy as np
import torch


def normalize_elevation(values: torch.Tensor | np.ndarray | float):
    return (values - load_elevation_normalization().mean_m) / load_elevation_normalization().std_m


def denormalize_elevation(values: torch.Tensor | np.ndarray | float):
    return values * load_elevation_normalization().std_m + load_elevation_normalization().mean_m


def meters_per_pixel(zoom: int) -> float:
    if isinstance(zoom, bool) or not isinstance(zoom, int) or not 0 <= zoom <= 20:
        raise ValueError("zoom must be an integer in 0..20")
    return 512.0 * 2.0 ** (10 - zoom)
