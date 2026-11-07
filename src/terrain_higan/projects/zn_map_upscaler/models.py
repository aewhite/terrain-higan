"""Neural models for map-based z(n) terrain upscaling."""

import math

from terrain_higan.dataset_stats import load_elevation_normalization

import torch
import torch.nn as nn
import torch.nn.functional as F

from terrain_higan.constants import TERRAIN_STATS, upscaler_sin_cos_frequencies
from terrain_higan.etopo.normalization import (
    apply_sin_cos_filters_at_frequencies,
    denormalize_residuals,
)
from terrain_higan.models.soft_clipper import SoftClipper
from terrain_higan.models.upscaling import (
    build_upscaler_network,
    UPSCALER_SHRINK as _CONVOLUTION_SHRINK,
    mean_preserving_bilinear_2x,
)

def upscale_input_map_2x(input_map: torch.Tensor) -> torch.Tensor:
    return F.interpolate(input_map, scale_factor=2, mode="nearest")


class ZnUpscalerModel(nn.Module):
    def __init__(
            self,
            *,
            z_level: int,
            layer_specs: str,
            sin_cos_frequencies: tuple[float, float] | None = None,
            stats=None, normalization=None,
    ) -> None:
        super().__init__()
        self.layer_specs = layer_specs
        self._network = build_upscaler_network(self.layer_specs)
        self.stats = stats = TERRAIN_STATS[z_level] if stats is None else stats
        self.normalization = load_elevation_normalization() if normalization is None else normalization
        self.residual_divisor = stats.residual_divisor
        self.sin_cos_frequencies = (sin_cos_frequencies if sin_cos_frequencies is not None
                                    else upscaler_sin_cos_frequencies(stats.patch_deviation_divisor))
        self.global_clipper = SoftClipper(stats.dataset_minimum_value, stats.dataset_maximum_value)
        self.residual_clipper = SoftClipper(
            math.asinh(stats.dataset_minimum_raw_residual / stats.residual_divisor),
            math.asinh(stats.dataset_maximum_raw_residual / stats.residual_divisor),
        )
        self._z_level = z_level

    def forward(
            self,
            input_map: torch.Tensor,
            noise: torch.Tensor,
    ) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        sin_cos_filters = apply_sin_cos_filters_at_frequencies(input_map, self.sin_cos_frequencies)
        normalized_residuals = self._network(torch.cat((input_map, sin_cos_filters, noise), dim=1))
        upscaled_input_map = upscale_input_map_2x(input_map)
        denormalized_residuals = denormalize_residuals(
            self.residual_clipper(normalized_residuals), self._z_level, residual_scale=self.residual_divisor,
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
        output_map = self.global_clipper(reference_input_map + denormalized_residuals)
        if self.training:
            return torch.cat((denormalized_residuals, output_map), dim=1)
        return output_map

    def clip_range_loss(self, real: torch.Tensor) -> torch.Tensor:
        parent = F.interpolate(F.avg_pool2d(real, 2, 2), scale_factor=2, mode="nearest")
        residual = torch.asinh((real - parent) / self.residual_divisor)
        return self.global_clipper.range_loss(real) + self.residual_clipper.range_loss(residual)
