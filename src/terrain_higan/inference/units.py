"""Elevation and horizontal-resolution conversions."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ElevationNormalization:
    """Elevation units stored in the z0 checkpoint."""

    mean_m: float
    std_m: float


def _default_normalization() -> ElevationNormalization:
    from .weights import checkpoint_path, default_weights_dir, load_z0_normalization

    return load_z0_normalization(default_weights_dir() / checkpoint_path(0))


def normalize_elevation(values: torch.Tensor | np.ndarray | float, normalization: ElevationNormalization | None = None):
    calibration = _default_normalization() if normalization is None else normalization
    return (values - calibration.mean_m) / calibration.std_m


def denormalize_elevation(values: torch.Tensor | np.ndarray | float, normalization: ElevationNormalization | None = None):
    calibration = _default_normalization() if normalization is None else normalization
    return values * calibration.std_m + calibration.mean_m


def meters_per_pixel(zoom: int) -> float:
    if isinstance(zoom, bool) or not isinstance(zoom, int) or not 0 <= zoom <= 20:
        raise ValueError("zoom must be an integer in 0..20")
    return 512.0 * 2.0 ** (10 - zoom)
