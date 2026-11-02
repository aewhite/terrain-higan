import torch
import torch.nn as nn

from terrain_higan.models import deep_conv2d
from terrain_higan.models.responsive_clipper import ResponsiveClipper
from terrain_higan.projects.z0_generator.config import (
    CONTEXT_LAYER_SPECS, CONTEXT_SHRINK, FINALIZATION_LAYER_SPECS,
    default_generator_output_clip_range,
)


class Z0Generator(nn.Module):
    """Combine 13x13 context with a direct noise path, within a 17x17 window."""

    def __init__(self, output_clip_range: tuple[float, float] | None = None) -> None:
        super().__init__()
        output_min, output_max = output_clip_range if output_clip_range is not None else default_generator_output_clip_range()
        self.context_network = deep_conv2d(1, CONTEXT_LAYER_SPECS, activation=nn.LeakyReLU)
        self.finalization_network = deep_conv2d(129, FINALIZATION_LAYER_SPECS, activation=nn.LeakyReLU)[:-1]
        self.output_clipper = ResponsiveClipper(output_min, output_max)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        context = self.context_network(noise)
        crop = CONTEXT_SHRINK // 2
        local_noise = noise[..., crop:-crop, crop:-crop]
        features = torch.cat((context, local_noise), dim=1)
        return self.output_clipper(self.finalization_network(features))
