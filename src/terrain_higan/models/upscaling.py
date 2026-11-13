"""Shared network builder and parent-mean-preserving terrain baselines."""

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.constants import UPSCALER_SHRINK
from terrain_higan.models.builders import deep_conv2d


def mean_preserving_bilinear(patches: torch.Tensor) -> torch.Tensor:
    """Upsample 2x, shifting each bilinear 2x2 block to its parent pixel's mean."""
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


def build_upscaler_network(layer_specs: str) -> nn.Sequential:
    """Build the configured network with a linear, single-channel output."""
    layers = deep_conv2d(9, layer_specs, activation=nn.LeakyReLU)
    if not isinstance(layers[-2], nn.Conv2d) or layers[-2].out_channels != 1:
        raise ValueError("Upscaler layer_specs must end with a single-channel convolution")
    return layers[:-1]
