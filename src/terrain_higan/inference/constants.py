"""Inference views of the shared training and preprocessing calibration."""

from terrain_higan.constants import (
    ELEVATION_MEAN_M,
    ELEVATION_STD_M,
    GENERATOR_OUTPUT_RANGE_M as Z0_OUTPUT_RANGE_M,
    SIN_COS_FREQUENCIES,
    UPSCALER_SHRINK,
    TERRAIN_STATS,
    Z0_SHRINK,
)


def residual_scale(zoom: int) -> float:
    return TERRAIN_STATS[zoom].residual_divisor
