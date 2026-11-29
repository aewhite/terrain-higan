"""Shared network builder and parent-mean-preserving terrain baselines."""

import torch
from torch.nn import functional as F

from terrain_higan.constants import UPSCALER_SHRINK


def mean_preserving_bilinear(patches: torch.Tensor, baseline: torch.Tensor | None = None) -> torch.Tensor:
    """Upsample 2x, shifting each bilinear 2x2 block to its parent pixel's mean."""
    if baseline is None:
        baseline = F.interpolate(patches, scale_factor=2, mode="bilinear", align_corners=False)
    correction = patches - F.avg_pool2d(baseline, 2)
    # Repeat block offsets with a resize that also supports dynamic map exports.
    return baseline + F.interpolate(correction, scale_factor=2, mode="nearest")


def upscale_input_map_2x(input_map: torch.Tensor, mode: str = "nearest") -> torch.Tensor:
    """Maps default to nearest parents; explicit checkpoint modes remain reproducible."""
    if mode == "mean_preserving_bilinear":
        return mean_preserving_bilinear(input_map)
    if mode == "nearest":
        return F.interpolate(input_map, scale_factor=2, mode="nearest")
    raise ValueError(f"Unsupported upscaler baseline: {mode}")
