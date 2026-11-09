"""Shared model geometry and training configuration.

Keep this module free of tensor and training dependencies so standalone inference
can load the same disk calibration used by preprocessing and training.
"""

import math

DEFAULT_HYPERPLANE_LOSS_WEIGHT = 0.1

SYNTHETIC_SOURCE_Z_LEVEL = 10


Z0_SHRINK = 16
# Twice the coarse convolution shrink (2 + 4), plus the fine shrink (2 + 2).
UPSCALER_SHRINK = 16


def upscaler_sin_cos_frequencies(patch_deviation_divisor: float) -> tuple[float, float]:
    """Generator feature frequencies matched to the critic's [-1, 1] elevation span."""
    high_frequency = 1.0 / (2.0 * math.sinh(1.0) * patch_deviation_divisor)
    return high_frequency / 8.0, high_frequency


# Dataset calibration is loaded lazily from data/stats/zN/stats.json.
from terrain_higan.dataset_stats import TerrainStats, TERRAIN_STATS
