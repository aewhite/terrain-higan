"""Inference views of the shared training and preprocessing calibration."""

from terrain_higan.constants import (
    UPSCALER_SHRINK,
    TERRAIN_STATS,
    Z0_SHRINK,
)


def residual_scale(zoom: int) -> float:
    return TERRAIN_STATS[zoom].residual_divisor
