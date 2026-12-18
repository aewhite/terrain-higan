"""Shared training geometry, configuration, and dataset calibration."""

DEFAULT_HYPERPLANE_LOSS_WEIGHT = 0.1

SYNTHETIC_SOURCE_Z_LEVEL = 10
MAX_ETOPO_PATCH_Z_LEVEL = 10
MAX_MAIN_REFINER_Z_LEVEL = 14


Z0_SHRINK = 16
# Fourteen pixels of convolution shrink and one trimmed center per edge.
UPSCALER_SHRINK = 16


# Dataset calibration is loaded lazily from data/stats/zN/stats.json.
from terrain_higan.dataset_stats import TerrainStats, TERRAIN_STATS
