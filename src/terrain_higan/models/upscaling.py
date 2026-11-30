"""Shared nearest-neighbor terrain baseline."""

import torch
from torch.nn import functional as F

from terrain_higan.constants import UPSCALER_SHRINK


def upscale_input_map_2x(input_map: torch.Tensor, mode: str = "nearest") -> torch.Tensor:
    """Upsample a map using the nearest parent value."""
    if mode == "nearest":
        return F.interpolate(input_map, scale_factor=2, mode="nearest")
    raise ValueError(f"Unsupported upscaler baseline: {mode}")
