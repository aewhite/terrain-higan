"""Inference-only model definitions compatible with current project checkpoints."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._layers import ElevationClipper, ScaledSinh, build_conv_network, center_2x2_blocks, upscaler_features
from .constants import DEFAULT_UPSCALER_LOG_PIXEL_STEP, UPSCALER_SHRINK
from .units import ElevationNormalization


class Z0Generator(nn.Module):
    def __init__(self, *, normalization: ElevationNormalization | None = None) -> None:
        super().__init__()
        self.context_network = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.LeakyReLU(),
            nn.Conv2d(32, 64, 3, dilation=3), nn.LeakyReLU(),
            nn.Conv2d(64, 128, 3, dilation=2), nn.LeakyReLU(),
        )
        self.finalization_network = nn.Sequential(
            nn.Conv2d(129, 64, 3), nn.LeakyReLU(),
            nn.Conv2d(64, 16, 3), nn.LeakyReLU(),
            nn.Conv2d(16, 4, 1), nn.LeakyReLU(),
            nn.Conv2d(4, 1, 1),
        )
        self.normalization = normalization
        self.global_clipper = ElevationClipper()

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        context = self.context_network(noise)
        # Match the valid context convolutions: remove six pixels per edge.
        features = torch.cat((context, noise[..., 6:-6, 6:-6]), dim=1)
        return self.global_clipper(self.finalization_network(features))


class Upscaler(nn.Module):
    """A map upscaler that composes residuals into elevation internally."""

    def __init__(self, *, layers: list[dict], preserve_parent_mean: bool = False) -> None:
        super().__init__()
        self._network = build_conv_network(layers)
        self.preserve_parent_mean = preserve_parent_mean
        self.output_response = ScaledSinh()
        self.residual_clipper = ElevationClipper()
        self.global_clipper = ElevationClipper()
        self.register_buffer("log_pixel_step", torch.tensor(DEFAULT_UPSCALER_LOG_PIXEL_STEP, dtype=torch.float32))

    def forward(self, input_map: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        if noise.shape[1] != 4:
            raise ValueError("noise must have four channels")
        upscaled_input = F.interpolate(input_map, scale_factor=2, mode="bilinear", align_corners=False)
        raw = self._network(upscaler_features(upscaled_input, noise, self.log_pixel_step))
        if self.preserve_parent_mean:
            correction = input_map - F.avg_pool2d(upscaled_input, 2)
            upscaled_input = upscaled_input + F.interpolate(correction, scale_factor=2, mode="nearest")
        residual = self.residual_clipper(self.output_response(raw))
        halo = UPSCALER_SHRINK // 2
        parent = upscaled_input[..., halo:-halo, halo:-halo]
        output = self.global_clipper(parent + residual)
        if self.preserve_parent_mean:
            output = parent + center_2x2_blocks(output - parent)
        return output
