"""Shared training geometry, configuration, and dataset calibration."""

import math

DEFAULT_HYPERPLANE_LOSS_WEIGHT = 0.1

SYNTHETIC_SOURCE_Z_LEVEL = 10
MAX_ETOPO_PATCH_Z_LEVEL = 10
MAX_MAIN_REFINER_Z_LEVEL = 14


Z0_SHRINK = 16
# Twice the coarse convolution shrink (2 + 4), plus the fine shrink (2 + 2).
UPSCALER_SHRINK = 16


# Preserve the original default high frequency of 1 / (2 * sinh(1)) at initialization.
DEFAULT_UPSCALER_LOG_PIXEL_STEP = math.log(math.sinh(1.0) / 2.0)


# Dataset calibration is loaded lazily from data/stats/zN/stats.json.
from terrain_higan.dataset_stats import TerrainStats, TERRAIN_STATS
