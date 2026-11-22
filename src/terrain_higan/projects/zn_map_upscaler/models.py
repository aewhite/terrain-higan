"""Neural models for map-based z(n) terrain upscaling."""

import torch
from torch import nn

from terrain_higan.constants import DEFAULT_UPSCALER_LOG_PIXEL_STEP
from terrain_higan.etopo.normalization import apply_sin_cos_filters_at_frequencies
from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.responsive_clipper import ResponsiveClipper
from terrain_higan.models.upscaling import (
    UPSCALER_SHRINK as _CONVOLUTION_SHRINK,
    build_upscaler_network,
    upscale_input_map_2x,
)


class ScaledSinh(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hs = nn.Parameter(torch.tensor(0.0))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sinh(self.hs.exp() * values)


class ScaledAsinh(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hs = nn.Parameter(torch.tensor(0.0))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.asinh(self.hs.exp() * values)


class ReferenceClipper(ResponsiveClipper):
    """Expand the clipping interval to cover every reference observed so far."""

    # Keep the initial, effectively unbounded interval valid in checkpoints.
    _UNBOUNDED = torch.finfo(torch.float32).max

    def __init__(self) -> None:
        super().__init__(-self._UNBOUNDED, self._UNBOUNDED)

    @torch.no_grad()
    def observe(self, references: torch.Tensor) -> None:
        lower, upper = torch.aminmax(references)
        self.min_x.copy_(torch.where(self.min_x <= -self._UNBOUNDED, lower, self.min_x.minimum(lower)))
        self.max_x.copy_(torch.where(self.max_x >= self._UNBOUNDED, upper, self.max_x.maximum(upper)))


def upscaler_sin_cos_frequencies(log_pixel_step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return low and high frequencies, with a quarter-cycle per typical step at the high frequency."""
    high = 0.25 * (-log_pixel_step).exp()
    return high / 8.0, high


class ZnUpscalerModel(nn.Module):
    """Train the residual upscaler with weights compatible with portable inference."""

    def __init__(self, layer_specs: str | nn.Sequential) -> None:
        super().__init__()
        self._network = build_upscaler_network(layer_specs) if isinstance(layer_specs, str) else layer_specs
        self.output_response = ScaledSinh()
        self.residual_clipper = ReferenceClipper()
        self.global_clipper = ReferenceClipper()
        self.log_pixel_step = nn.Parameter(torch.tensor(DEFAULT_UPSCALER_LOG_PIXEL_STEP, dtype=torch.float32))

    def forward(self, input_map: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        noise = torch.clamp(noise, -5.0, 5.0)
        frequencies = upscaler_sin_cos_frequencies(self.log_pixel_step.detach())
        sin_cos = apply_sin_cos_filters_at_frequencies(input_map, frequencies)
        raw = self._network(torch.cat((input_map, sin_cos, noise), dim=1))
        residual = self.residual_clipper(self.output_response(raw))
        parent = upscale_input_map_2x(input_map, "nearest")
        halo = _CONVOLUTION_SHRINK // 2
        output = self.global_clipper(parent[..., halo:-halo, halo:-halo] + residual)
        if self.training:
            return torch.cat((raw, residual, output), dim=1)
        return output


def log_pixel_step_loss(log_pixel_step: torch.Tensor, parent_maps: torch.Tensor) -> torch.Tensor:
    """Fit the mean log magnitude of nonzero horizontal and vertical steps."""
    with torch.no_grad():
        dx = (parent_maps[..., 1:] - parent_maps[..., :-1]).abs()
        dy = (parent_maps[..., 1:, :] - parent_maps[..., :-1, :]).abs()
        steps = torch.cat((dx.flatten(), dy.flatten()))
        nonzero = steps > 0
        count = nonzero.sum()
        log_sum = torch.where(nonzero, steps, 1.0).log().sum()
        target = torch.where(count > 0, log_sum / count.clamp_min(1), log_pixel_step)
    return (log_pixel_step - target).square()


class ZnPatchCritic(nn.Module):
    """Score normalized detail with each patch's mean elevation as context."""

    def __init__(self, layer_specs: str) -> None:
        super().__init__()
        self.input_normalization = ScaledAsinh()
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
