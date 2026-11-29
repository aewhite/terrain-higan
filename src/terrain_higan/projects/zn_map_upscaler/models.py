"""Neural models for map-based z(n) terrain upscaling."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.constants import DEFAULT_UPSCALER_LOG_PIXEL_STEP
from terrain_higan.etopo.normalization import apply_sin_cos_filters_at_frequencies
from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.responsive_clipper import ResponsiveClipper
from terrain_higan.models.upscaling import (
    UPSCALER_SHRINK as _CONVOLUTION_SHRINK,
    mean_preserving_bilinear,
)
from terrain_higan.training.patch_calibration import AsinhFit, PatchCalibration


class ScaledSinh(nn.Module):
    def __init__(self, vs: float, vh: float) -> None:
        super().__init__()
        self.register_buffer("vs", torch.tensor(vs, dtype=torch.float32))
        self.register_buffer("vh", torch.tensor(vh, dtype=torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sinh(values / self.vs) / self.vh


UNIT_FIT = AsinhFit(vs=1.0, vh=1.0, stddev=1.0, peak=0.0)
UPSCALED_INPUT_CHANNELS = 6


class FineGridUpscalerNetwork(nn.Sequential):
    """Run valid convolutions with the original fine-grid features at every layer."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        values = features
        margin = 0
        for index, layer in enumerate(self):
            if isinstance(layer, nn.Conv2d):
                if index:
                    original = features[..., margin:-margin, margin:-margin] if margin else features
                    values = torch.cat((values, original), dim=1)
                margin += layer.dilation[0] * (layer.kernel_size[0] // 2)
            values = layer(values)
        return values


def upscaler_sin_cos_frequencies(log_pixel_step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return low and high frequencies, with a quarter-cycle per typical step at the high frequency."""
    high = 0.25 * (-log_pixel_step).exp()
    return high / 8.0, high


def _build_upscaler_network(layer_specs: str) -> FineGridUpscalerNetwork:
    layers: list[nn.Module] = []
    in_channels = UPSCALED_INPUT_CHANNELS
    margin = 0
    for spec in layer_specs.split():
        channels, kernel, stride, dilation = parse_conv2d_layer_spec(spec)
        if stride != 1 or kernel % 2 == 0:
            raise ValueError("Upscaler convolutions require odd kernels and unit stride")
        layers.extend((nn.Conv2d(in_channels, channels, kernel, dilation=dilation), nn.LeakyReLU()))
        in_channels = channels + UPSCALED_INPUT_CHANNELS
        margin += dilation * (kernel // 2)
    if 2 * (margin + 1) != _CONVOLUTION_SHRINK:
        raise ValueError("Upscaler convolutions must shrink the fine grid by 14 pixels")
    return FineGridUpscalerNetwork(*layers[:-1])


def _center_2x2_blocks(values: torch.Tensor) -> torch.Tensor:
    # Pad by one block to support dynamic exports with just one parent row or column.
    blocks = F.pixel_unshuffle(F.pad(values, (0, 2, 0, 2)), 2)
    return F.pixel_shuffle(blocks - blocks.mean(dim=1, keepdim=True), 2)[..., :-2, :-2]


class ZnUpscalerModel(nn.Module):
    """Train the residual upscaler with weights compatible with portable inference."""

    def __init__(
        self, layer_specs: str | FineGridUpscalerNetwork, *, calibration: PatchCalibration | None = None,
        preserve_parent_mean: bool = False,
    ) -> None:
        super().__init__()
        self._network = _build_upscaler_network(layer_specs) if isinstance(layer_specs, str) else layer_specs
        if self._network[-1].out_channels != 1:
            raise ValueError("Upscaler output must have one residual channel")
        self.preserve_parent_mean = preserve_parent_mean
        fit = UNIT_FIT
        log_pixel_step = DEFAULT_UPSCALER_LOG_PIXEL_STEP
        if calibration is None:
            limit = torch.finfo(torch.float32).max
            self.residual_clipper = ResponsiveClipper(-limit, limit)
            self.global_clipper = ResponsiveClipper(-limit, limit)
        else:
            fit = calibration.asinh.residual
            frequency = calibration.sin_cos.high_frequency
            if fit is None or frequency is None or frequency <= 0:
                raise ValueError(f"Missing residual fit or sin/cos frequency for z{calibration.z_level}")
            log_pixel_step = math.log(0.25 / frequency)
            residual = calibration.ranges.residual
            elevation = calibration.ranges.elevation
            self.residual_clipper = ResponsiveClipper(residual.minimum, residual.maximum)
            self.global_clipper = ResponsiveClipper(elevation.minimum, elevation.maximum)
        self.output_response = ScaledSinh(fit.vs, fit.vh)
        self.register_buffer("log_pixel_step", torch.tensor(log_pixel_step, dtype=torch.float32))

    def forward(self, input_map: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        parent = F.interpolate(input_map, scale_factor=2, mode="bilinear", align_corners=False)
        # The outermost bilinear sample depends on pixels outside a cropped parent tile.
        elevation = parent[..., 1:-1, 1:-1]
        sin_cos = apply_sin_cos_filters_at_frequencies(elevation, upscaler_sin_cos_frequencies(self.log_pixel_step))
        fine_noise = F.pixel_shuffle(noise.clamp(-5.0, 5.0), 2)[..., 1:-1, 1:-1]
        raw = self._network(torch.cat((elevation, sin_cos, fine_noise), dim=1))
        residual = self.residual_clipper(self.output_response(raw))
        if self.preserve_parent_mean:
            parent = mean_preserving_bilinear(input_map, parent)
        halo = _CONVOLUTION_SHRINK // 2
        parent = parent[..., halo:-halo, halo:-halo]
        output = self.global_clipper(parent + residual)
        if self.preserve_parent_mean:
            residual = _center_2x2_blocks(output - parent)
            output = parent + residual
        if self.training:
            return torch.cat((raw, residual, output), dim=1)
        return output


class ZnPatchCritic(nn.Module):
    """Score calibrated detail with each patch's mean elevation as context."""

    def __init__(self, layer_specs: str) -> None:
        super().__init__()
        first, *remaining = layer_specs.split()
        channels, kernel, stride, dilation = parse_conv2d_layer_spec(first)
        self.first_layer = ContextAwareConv2d(
            1, channels, context_channels=1, kernel_size=kernel, stride=stride, dilation=dilation,
            activation=nn.LeakyReLU if remaining else nn.Identity,
        )
        self.network = (
            deep_conv2d(channels, " ".join(remaining), activation=nn.LeakyReLU)[:-1]
            if remaining else nn.Identity()
        )

    def forward(self, normalized_patches: torch.Tensor, patch_means: torch.Tensor) -> torch.Tensor:
        features = self.first_layer(normalized_patches, patch_means)
        return self.network(features).flatten(1)
