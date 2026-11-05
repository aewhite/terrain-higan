"""Terrain upscaling from local slopes with parent-mean preservation."""

import torch
from torch import nn
import torch.nn.functional as F

from terrain_higan.constants import UPSCALER_SHRINK
from terrain_higan.models.builders import deep_conv2d


def build_upscaler_network(layer_specs: str) -> nn.Sequential:
    """Build the configured network with a linear, single-channel output."""
    layers = deep_conv2d(9, layer_specs, activation=nn.LeakyReLU)
    if not isinstance(layers[-2], nn.Conv2d) or layers[-2].out_channels != 1:
        raise ValueError("Upscaler layer_specs must end with a single-channel convolution")
    return layers[:-1]


def mean_preserving_bilinear_2x(input_map: torch.Tensor) -> torch.Tensor:
    """Upscale N1HW maps with H, W > 1, preserving each parent's 2x2 mean."""
    gx = torch.cat((
        input_map[..., 1:2] - input_map[..., :1],
        (input_map[..., 2:] - input_map[..., :-2]) * 0.5,
        input_map[..., -1:] - input_map[..., -2:-1],
    ), dim=-1)
    gy = torch.cat((
        input_map[..., 1:2, :] - input_map[..., :1, :],
        (input_map[..., 2:, :] - input_map[..., :-2, :]) * 0.5,
        input_map[..., -1:, :] - input_map[..., -2:-1, :],
    ), dim=-2)
    left = input_map - gx * 0.25
    right = input_map + gx * 0.25
    vertical_offset = gy * 0.25
    children = torch.cat((
        left - vertical_offset, right - vertical_offset,
        left + vertical_offset, right + vertical_offset,
    ), dim=1)
    # Pixel shuffle interleaves each parent's four children in row-major order.
    return F.pixel_shuffle(children, upscale_factor=2)
