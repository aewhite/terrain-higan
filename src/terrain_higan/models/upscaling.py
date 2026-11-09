"""Shared network builder for nearest-parent terrain upscalers."""

from torch import nn

from terrain_higan.constants import UPSCALER_SHRINK
from terrain_higan.models.builders import deep_conv2d


def build_upscaler_network(layer_specs: str) -> nn.Sequential:
    """Build the configured network with a linear, single-channel output."""
    layers = deep_conv2d(9, layer_specs, activation=nn.LeakyReLU)
    if not isinstance(layers[-2], nn.Conv2d) or layers[-2].out_channels != 1:
        raise ValueError("Upscaler layer_specs must end with a single-channel convolution")
    return layers[:-1]
