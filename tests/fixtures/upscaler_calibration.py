"""Explicit synthetic calibration for upscaler model tests."""

import torch

from terrain_higan.constants import DEFAULT_UPSCALER_LOG_PIXEL_STEP
from terrain_higan.projects.zn_map_upscaler.models import UpscalerCalibration
from terrain_higan.training.patch_calibration import ValueRange

_LIMIT = torch.finfo(torch.float32).max
TEST_UPSCALER_CALIBRATION = UpscalerCalibration(
    residual_vs=1.0,
    residual_vh=1.0,
    log_pixel_step=DEFAULT_UPSCALER_LOG_PIXEL_STEP,
    residual=ValueRange(-_LIMIT, _LIMIT),
    elevation=ValueRange(-_LIMIT, _LIMIT),
)
