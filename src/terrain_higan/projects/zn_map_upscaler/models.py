"""Neural models for map-based z(n) terrain upscaling."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from terrain_higan.constants import SIN_COS_FREQUENCIES, TERRAIN_STATS
from terrain_higan.etopo.normalization import (
    apply_sin_cos_filters_at_frequencies,
    denormalize_residuals,
    level_elevation_clip_range,
)
from terrain_higan.models import deep_conv2d
from terrain_higan.models.responsive_clipper import ResponsiveClipper
from terrain_higan.models.upscaling import (
    UPSCALER_LAYER_SPECS,
    UPSCALER_SHRINK as _CONVOLUTION_SHRINK,
    mean_preserving_bilinear_2x,
)

_INPUT_CHANNELS = 9
_RESIDUAL_CHANNELS = 1


def upscale_input_map_2x(input_map: torch.Tensor) -> torch.Tensor:
    return F.interpolate(input_map, scale_factor=2, mode="nearest")


class ZnUpscalerModel(nn.Module):
    def __init__(
            self,
            *,
            z_level: int,
            layer_channels: tuple[int, ...],
    ) -> None:
        super().__init__()
        if len(layer_channels) != 4:
            raise ValueError("layer_channels must contain four entries")
        self._network = nn.Sequential(
            deep_conv2d(_INPUT_CHANNELS, UPSCALER_LAYER_SPECS.format(*layer_channels), activation=nn.LeakyReLU),
            nn.Conv2d(layer_channels[-1], _RESIDUAL_CHANNELS, kernel_size=1),
        )
        stats = TERRAIN_STATS[z_level]
        self._normalized_residual_clipper = ResponsiveClipper(-5.0, 5.0)
        self._residual_clipper = ResponsiveClipper(
            stats.dataset_minimum_raw_residual,
            stats.dataset_maximum_raw_residual,
        )
        self._output_clipper = ResponsiveClipper(*level_elevation_clip_range(z_level))
        self._z_level = z_level

    def forward(
            self,
            input_map: torch.Tensor,
            noise: torch.Tensor,
    ) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        sin_cos_filters = apply_sin_cos_filters_at_frequencies(input_map, SIN_COS_FREQUENCIES)
        normalized_residuals = self._network(torch.cat((input_map, sin_cos_filters, noise), dim=1))
        upscaled_input_map = upscale_input_map_2x(input_map)
        denormalized_residuals = denormalize_residuals(
            self._normalized_residual_clipper(normalized_residuals), self._z_level,
        )
        crop_size = _CONVOLUTION_SHRINK // 2
        base_input_map = mean_preserving_bilinear_2x(input_map)[
            ..., crop_size:-crop_size, crop_size:-crop_size
        ]
        # Residual statistics measure every change relative to the nearest-upscaled parent.
        reference_input_map = upscaled_input_map[
            ..., crop_size:-crop_size, crop_size:-crop_size
        ]
        denormalized_residuals = denormalized_residuals + (
            base_input_map - reference_input_map
        )
        denormalized_corrected_residuals = self._residual_clipper(denormalized_residuals)
        output_map = self._output_clipper(
            reference_input_map + denormalized_corrected_residuals
        )
        if self.training:
            return torch.cat((denormalized_residuals, output_map), dim=1)
        return output_map
