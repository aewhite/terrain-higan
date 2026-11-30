from terrain_higan.dataset_stats import load_elevation_normalization

import torch
import torch.nn as nn

from terrain_higan.models.responsive_clipper import ResponsiveClipper
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.projects.z0_generator.config import (
    GENERATOR_LAYER_SPECS,
)


class Z0Generator(nn.Module):
    """Generate a field with noise concatenated throughout the convolution stack."""

    def __init__(self, *, stats=None, normalization=None) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1
        for spec in GENERATOR_LAYER_SPECS.split():
            channels, kernel, stride, dilation = parse_conv2d_layer_spec(spec)
            layers.extend((nn.Conv2d(in_channels, channels, kernel, stride=stride, dilation=dilation), nn.LeakyReLU()))
            in_channels = channels + 1
        self.network = nn.Sequential(*layers[:-1])
        self.stats = stats = TERRAIN_STATS[0] if stats is None else stats
        self.normalization = load_elevation_normalization() if normalization is None else normalization
        self.global_clipper = ResponsiveClipper(stats.dataset_minimum_value, stats.dataset_maximum_value)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        values = noise
        margin = 0
        for index, layer in enumerate(self.network):
            if isinstance(layer, nn.Conv2d):
                if index:
                    original = noise[..., margin:-margin, margin:-margin] if margin else noise
                    values = torch.cat((values, original), dim=1)
                margin += layer.dilation[0] * (layer.kernel_size[0] // 2)
            values = layer(values)
        return self.global_clipper(values)


class PatchCritic(nn.Module):
    """Score normalized residual patches with elevation-conditioned convolutions."""

    def __init__(self, layer_specs: str) -> None:
        super().__init__()
        first_spec, *remaining_specs = layer_specs.split()
        first_channels, first_kernel, first_stride, first_dilation = parse_conv2d_layer_spec(first_spec)
        self.first_layer = ContextAwareConv2d(
            1, first_channels, context_channels=1, kernel_size=first_kernel,
            stride=first_stride, dilation=first_dilation,
        )
        # Keep all score channels from the configured tail. Only remove the
        # last activation, leaving each critic score unrestricted.
        self.network = nn.Sequential(
            nn.LeakyReLU(),
            *deep_conv2d(first_channels, " ".join(remaining_specs), activation=nn.LeakyReLU)[:-1],
        )
        # Activate elevation conditioning from the start of training.
        nn.init.normal_(self.first_layer.linear.weight, std=0.02)

    def forward(self, normalized_patches: torch.Tensor, target_elevation: torch.Tensor) -> torch.Tensor:
        """Return [B, C*H*W] scores, preserving all configured output positions."""
        features = self.first_layer(normalized_patches, target_elevation)
        return self.network(features).flatten(start_dim=1)
