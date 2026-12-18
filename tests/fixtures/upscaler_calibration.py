"""Explicit synthetic calibration for upscaler model tests."""

import torch

from terrain_higan.projects.zn_map_upscaler.models import UpscalerCalibration
from terrain_higan.training.patch_calibration import ValueRange

_LIMIT = torch.finfo(torch.float32).max
TEST_UPSCALER_CALIBRATION = UpscalerCalibration(
    residual_vs=1.0,
    residual_vh=1.0,
    cardinal_difference_asinh_divisor=0.125,
    residual=ValueRange(-_LIMIT, _LIMIT),
    elevation=ValueRange(-_LIMIT, _LIMIT),
)
