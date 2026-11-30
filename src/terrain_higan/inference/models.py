"""Inference-only model definitions compatible with current project checkpoints."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._layers import ElevationClipper, ScaledSinh, build_conv_network, upscaler_features
from .constants import DEFAULT_UPSCALER_LOG_PIXEL_STEP, UPSCALER_SHRINK
from .units import ElevationNormalization


class Z0Generator(nn.Module):
    def __init__(self, *, normalization: ElevationNormalization | None = None) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, 5), nn.LeakyReLU(),
            nn.Conv2d(33, 64, 3, dilation=2), nn.LeakyReLU(),
            nn.Conv2d(65, 128, 3, dilation=2), nn.LeakyReLU(),
            nn.Conv2d(129, 64, 3), nn.LeakyReLU(),
            nn.Conv2d(65, 16, 3), nn.LeakyReLU(),
            nn.Conv2d(17, 4, 1), nn.LeakyReLU(),
            nn.Conv2d(5, 1, 1),
        )
        self.normalization = normalization
        self.global_clipper = ElevationClipper()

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


class Upscaler(nn.Module):
    """A map upscaler that composes residuals into elevation internally."""

    def __init__(self, *, layers: list[dict]) -> None:
        super().__init__()
        self._network = build_conv_network(layers)
        self.output_response = ScaledSinh()
        self.residual_clipper = ElevationClipper()
        self.global_clipper = ElevationClipper()
        self.register_buffer("log_pixel_step", torch.tensor(DEFAULT_UPSCALER_LOG_PIXEL_STEP, dtype=torch.float32))

    def forward(self, input_map: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        if noise.shape[1] != 4:
            raise ValueError("noise must have four channels")
        upscaled_input = F.interpolate(input_map, scale_factor=2, mode="bilinear", align_corners=False)
        raw = self._network(upscaler_features(upscaled_input, noise, self.log_pixel_step))
        residual = self.residual_clipper(self.output_response(raw))
        halo = UPSCALER_SHRINK // 2
        parent = upscaled_input[..., halo:-halo, halo:-halo]
        output = self.global_clipper(parent + residual)
        return output
