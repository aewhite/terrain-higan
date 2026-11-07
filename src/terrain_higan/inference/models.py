"""Inference-only model definitions compatible with current project checkpoints."""

import math

from terrain_higan.dataset_stats import load_elevation_normalization

import torch
import torch.nn as nn
import torch.nn.functional as functional

from terrain_higan.constants import TERRAIN_STATS, upscaler_sin_cos_frequencies
from terrain_higan.models.soft_clipper import SoftClipper
from terrain_higan.models import deep_conv2d
from terrain_higan.models.upscaling import (
    build_upscaler_network,
    mean_preserving_bilinear_2x,
)

from .constants import UPSCALER_SHRINK


class Z0Generator(nn.Module):
    def __init__(self, *, stats=None, normalization=None) -> None:
        super().__init__()
        self.context_network = deep_conv2d(1, "c32/k3 c64/k3/d3 c128/k3/d2", activation=nn.LeakyReLU)
        self.finalization_network = deep_conv2d(129, "c64/k3 c16/k3 c4/k1 c1/k1", activation=nn.LeakyReLU)[:-1]
        self.stats = stats = TERRAIN_STATS[0] if stats is None else stats
        self.normalization = load_elevation_normalization() if normalization is None else normalization
        self.global_clipper = SoftClipper(stats.dataset_minimum_value, stats.dataset_maximum_value)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        context = self.context_network(noise)
        # Match the valid context convolutions: remove six pixels per edge.
        features = torch.cat((context, noise[..., 6:-6, 6:-6]), dim=1)
        return self.global_clipper(self.finalization_network(features))


class Upscaler(nn.Module):
    """A map upscaler that composes residuals into elevation internally."""

    def __init__(
        self,
        *,
        checkpoint_zoom: int,
        layer_specs: str,
        sin_cos_frequencies: tuple[float, float] | None = None,
        stats=None, normalization=None,
    ) -> None:
        super().__init__()
        if not 1 <= checkpoint_zoom <= 20:
            raise ValueError("checkpoint_zoom must be in 1..20")
        self.layer_specs = layer_specs
        self._network = build_upscaler_network(self.layer_specs)
        self._checkpoint_zoom = checkpoint_zoom
        self.stats = stats = TERRAIN_STATS[checkpoint_zoom] if stats is None else stats
        self.normalization = load_elevation_normalization() if normalization is None else normalization
        self.residual_divisor = stats.residual_divisor
        self.global_clipper = SoftClipper(stats.dataset_minimum_value, stats.dataset_maximum_value)
        self.residual_clipper = SoftClipper(
            math.asinh(stats.dataset_minimum_raw_residual / stats.residual_divisor),
            math.asinh(stats.dataset_maximum_raw_residual / stats.residual_divisor),
        )
        self.sin_cos_frequencies = (sin_cos_frequencies if sin_cos_frequencies is not None
                                    else upscaler_sin_cos_frequencies(stats.patch_deviation_divisor))

    def forward(self, input_map: torch.Tensor, noise: torch.Tensor, *, destination_zoom: int) -> torch.Tensor:
        if destination_zoom != self._checkpoint_zoom:
            raise ValueError("Upscaler checkpoint must match destination_zoom")
        if noise.shape[1] != 4:
            raise ValueError("noise must have four channels")
        noise = torch.clamp(noise, -5.0, 5.0)
        features = [input_map]
        for frequency in self.sin_cos_frequencies:
            phase = frequency * 2.0 * torch.pi * input_map
            features.extend((torch.sin(phase), torch.cos(phase)))
        features.append(noise)
        normalized_residual = self._network(torch.cat(features, dim=1))
        upscaled_input = functional.interpolate(input_map, scale_factor=2, mode="nearest")
        residual = torch.sinh(self.residual_clipper(normalized_residual)) * self.residual_divisor
        halo = UPSCALER_SHRINK // 2
        parent = mean_preserving_bilinear_2x(input_map)[..., halo:-halo, halo:-halo]
        # Residual statistics measure every change relative to the nearest-upscaled parent.
        reference_parent = upscaled_input[
            ..., halo:-halo, halo:-halo
        ]
        residual = residual + (parent - reference_parent)
        parent = reference_parent
        return self.global_clipper(parent + residual)
