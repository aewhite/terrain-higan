from terrain_higan.dataset_stats import load_elevation_normalization

import torch
import torch.nn as nn

from terrain_higan.models.soft_clipper import SoftClipper
from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.models import deep_conv2d
from terrain_higan.projects.z0_generator.config import (
    CONTEXT_LAYER_SPECS, CONTEXT_SHRINK, FINALIZATION_LAYER_SPECS,
)


class Z0Generator(nn.Module):
    """Combine 13x13 context with a direct noise path, within a 17x17 window."""

    def __init__(self, *, stats=None, normalization=None) -> None:
        super().__init__()
        self.context_network = deep_conv2d(1, CONTEXT_LAYER_SPECS, activation=nn.LeakyReLU)
        self.finalization_network = deep_conv2d(129, FINALIZATION_LAYER_SPECS, activation=nn.LeakyReLU)[:-1]
        self.stats = stats = TERRAIN_STATS[0] if stats is None else stats
        self.normalization = load_elevation_normalization() if normalization is None else normalization
        self.global_clipper = SoftClipper(stats.dataset_minimum_value, stats.dataset_maximum_value)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        context = self.context_network(noise)
        crop = CONTEXT_SHRINK // 2
        local_noise = noise[..., crop:-crop, crop:-crop]
        features = torch.cat((context, local_noise), dim=1)
        return self.global_clipper(self.finalization_network(features))

    def clip_range_loss(self, real: torch.Tensor) -> torch.Tensor:
        return self.global_clipper.range_loss(real)
