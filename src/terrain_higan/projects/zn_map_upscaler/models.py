"""Neural models for map-based z(n) terrain upscaling."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.responsive_clipper import ResponsiveClipper, responsive_clip
from terrain_higan.constants import (
    UPSCALER_SHRINK as _CONVOLUTION_SHRINK,
)
from terrain_higan.training.patch_calibration import AsinhFit, PatchCalibration, ValueRange


class ScaledSinh(nn.Module):
    def __init__(self, vs: float, vh: float) -> None:
        super().__init__()
        self.register_buffer("vs", torch.tensor(vs, dtype=torch.float32))
        self.register_buffer("vh", torch.tensor(vh, dtype=torch.float32))

    def forward(self, values: torch.Tensor, minimum: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
        # Transform the residual bounds before decoding so the sinh derivative is
        # evaluated at the boundary even when an inward gradient passes through.
        limit = math.log(torch.finfo(values.dtype).max) - 1.0
        bounds = torch.asinh(torch.stack((minimum, maximum)) * self.vh).clamp(-limit, limit)
        argument = responsive_clip(values / self.vs, *bounds.unbind())
        return torch.sinh(argument) / self.vh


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


class CardinalDifferences(nn.Module):
    """Compute north, east, south, and west neighbor minus center with a valid convolution."""

    def __init__(self) -> None:
        super().__init__()
        kernel = torch.tensor((
            ((0, 1, 0), (0, -1, 0), (0, 0, 0)),
            ((0, 0, 0), (0, -1, 1), (0, 0, 0)),
            ((0, 0, 0), (0, -1, 0), (0, 1, 0)),
            ((0, 0, 0), (1, -1, 0), (0, 0, 0)),
        ), dtype=torch.float32).unsqueeze(1)
        self.register_buffer("kernel", kernel, persistent=False)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        return F.conv2d(grid, self.kernel)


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


@dataclass(frozen=True)
class UpscalerCalibration:
    residual_vs: float
    residual_vh: float
    cardinal_difference_asinh_divisor: float
    residual: ValueRange
    elevation: ValueRange

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value <= 0 for value in (self.residual_vs, self.residual_vh)):
            raise ValueError("Upscaler residual calibration scales must be positive and finite")
        if not math.isfinite(self.cardinal_difference_asinh_divisor) or self.cardinal_difference_asinh_divisor <= 0:
            raise ValueError("Upscaler cardinal difference asinh divisor must be positive and finite")
        for bounds in (self.residual, self.elevation):
            if not (math.isfinite(bounds.minimum) and math.isfinite(bounds.maximum)
                    and bounds.minimum <= bounds.maximum):
                raise ValueError("Upscaler clipping bounds must be finite and ordered")

    @classmethod
    def from_patch_calibration(cls, calibration: PatchCalibration) -> "UpscalerCalibration":
        fit = calibration.asinh.residual
        divisor = calibration.cardinal_difference_asinh_divisor
        if fit is None or divisor is None:
            raise ValueError(f"Missing residual or cardinal difference asinh fit for z{calibration.z_level}")
        return cls(fit.vs, fit.vh, divisor,
                   calibration.ranges.residual, calibration.ranges.elevation)


class ZnUpscalerModel(nn.Module):
    """Train the residual upscaler with weights compatible with portable inference."""

    def __init__(
        self, layer_specs: str | FineGridUpscalerNetwork, *, calibration: UpscalerCalibration,
    ) -> None:
        super().__init__()
        self._network = _build_upscaler_network(layer_specs) if isinstance(layer_specs, str) else layer_specs
        if self._network[-1].out_channels != 1:
            raise ValueError("Upscaler output must have one residual channel")
        self.residual_clipper = ResponsiveClipper(calibration.residual.minimum, calibration.residual.maximum)
        self.global_clipper = ResponsiveClipper(calibration.elevation.minimum, calibration.elevation.maximum)
        self.output_response = ScaledSinh(calibration.residual_vs, calibration.residual_vh)
        self.cardinal_differences = CardinalDifferences()
        self.register_buffer(
            "cardinal_difference_asinh_divisor",
            torch.tensor(calibration.cardinal_difference_asinh_divisor, dtype=torch.float32),
        )

    def forward(self, input_map: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        parent = F.interpolate(input_map, scale_factor=2, mode="bilinear", align_corners=False)
        # Keep the outermost bilinear samples only as neighbors of the feature centers.
        elevation = parent[..., 1:-1, 1:-1]
        differences = (self.cardinal_differences(parent) / self.cardinal_difference_asinh_divisor).asinh()
        fine_noise = F.pixel_shuffle(noise.clamp(-5.0, 5.0), 2)[..., 1:-1, 1:-1]
        raw = self._network(torch.cat((elevation, differences, fine_noise), dim=1))
        residual = self.output_response(raw, *self.residual_clipper.ordered_bounds())
        halo = _CONVOLUTION_SHRINK // 2
        parent = parent[..., halo:-halo, halo:-halo]
        output = self.global_clipper(parent + residual)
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
