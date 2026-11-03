"""Define the mean-conditioned patch generator and its conditional critic.

The generator encodes spatial noise and coordinates into an elevation-conditioned
context vector, then conditions local convolutions on that vector and elevation.
It enforces the requested mean after inverse sinh, clips to the zoom's pixel bounds, and
provides consistent elevation-space and asinh-space patches for training.
The critic keeps normalized residual patches spatial and conditions its first
convolution on target elevation. Critic convolutions and the context projection
use ordinary unnormalized weights, with an unrestricted final score convolution.
"""

import math

import torch
from torch import nn

from terrain_higan.models.patch_critic import PatchCritic
from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.responsive_clipper import ResponsiveClipper
from terrain_higan.etopo.normalization import level_elevation_clip_range
from terrain_higan.projects.patch_generator_etopo.config import (
    DEFAULT_GENERATOR_LAYER_SPECS, ENCODER_LAYER_SPECS_BY_PATCH_SIZE, validate_generator_layout,
)


class PatchGenerator(nn.Module):
    coordinates: torch.Tensor

    def __init__(
        self, *, z_level: int, patch_size: int, patch_deviation_divisor: float, encoder_layer_specs: str | None = None,
        generator_layer_specs: str = DEFAULT_GENERATOR_LAYER_SPECS, normalized_clip: float = 5.0,
    ) -> None:
        super().__init__()
        self.z_level = z_level
        elevation_bounds = level_elevation_clip_range(z_level)
        if not math.isfinite(patch_deviation_divisor) or patch_deviation_divisor <= 0:
            raise ValueError("patch_deviation_divisor must be finite and positive")
        if encoder_layer_specs is None:
            encoder_layer_specs = ENCODER_LAYER_SPECS_BY_PATCH_SIZE[patch_size]
        self.context_channels = validate_generator_layout(patch_size, encoder_layer_specs, generator_layer_specs)
        self.architecture = dict(
            patch_size=patch_size, encoder_layer_specs=encoder_layer_specs,
            generator_layer_specs=generator_layer_specs, normalized_clip=normalized_clip,
        )
        self.patch_size = patch_size
        self.noise_shape = (1, patch_size + 4, patch_size + 4)
        self.normalized_clip = normalized_clip
        self.register_buffer("patch_deviation_divisor", torch.tensor(patch_deviation_divisor))
        coordinates = torch.linspace(-2, 2, patch_size + 4)
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        # register_buffer assigns self.coordinates, saves it, and moves it with the model.
        self.register_buffer("coordinates", torch.stack((x, y)).unsqueeze(0))

        first_spec, *remaining_specs = encoder_layer_specs.split()
        channels, kernel, stride, dilation = parse_conv2d_layer_spec(first_spec)
        self.encoder_first_layer = ContextAwareConv2d(
            3, channels, context_channels=1, kernel_size=kernel, stride=stride, dilation=dilation,
        )
        self.encoder = nn.Sequential(nn.LeakyReLU())
        if remaining_specs:
            self.encoder.extend(deep_conv2d(channels, " ".join(remaining_specs), activation=nn.LeakyReLU))

        first_spec, *remaining_specs = generator_layer_specs.split()
        channels, kernel, stride, dilation = parse_conv2d_layer_spec(first_spec)
        self.generator_first_layer = ContextAwareConv2d(
            3, channels, context_channels=self.context_channels + 1,
            kernel_size=kernel, stride=stride, dilation=dilation,
        )
        # Leave the final asinh prediction unrestricted before responsive clipping.
        self.convolutions = nn.Sequential(
            nn.LeakyReLU(),
            *deep_conv2d(channels, " ".join(remaining_specs), activation=nn.LeakyReLU)[:-1],
        )
        self.clipper = ResponsiveClipper(-normalized_clip, normalized_clip)
        self.elevation_clipper = ResponsiveClipper(*elevation_bounds)

    def forward(
        self, noise: torch.Tensor, target_elevation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return elevation patch, canonical asinh patch, and removed mean drift.

        Noise is [B, 1, H+4, W+4], targets are [B, 1], patches are [B, 1, H, W],
        and drift is [B, 1, 1, 1] in universal normalized elevation units.
        Drift retains gradients so training can penalize the discarded offset.
        Zoom-specific elevation clipping after mean correction can change the final mean.
        """
        inputs = torch.cat((noise, self.coordinates.expand(noise.shape[0], -1, -1, -1)), dim=1)
        encoded = self.encoder(self.encoder_first_layer(inputs, target_elevation)).flatten(start_dim=1)
        context = torch.cat((encoded, target_elevation), dim=1)
        features = self.generator_first_layer(inputs, context)
        normalized_output = self.convolutions(features)
        clipped = self.clipper(normalized_output)
        deviations = torch.sinh(clipped) * self.patch_deviation_divisor
        drift = deviations.mean(dim=(2, 3), keepdim=True)
        deviations = deviations - drift
        patch = self.elevation_clipper(deviations + target_elevation.reshape(-1, 1, 1, 1))
        # Centering after sinh changes the asinh representation: the raw network
        # output no longer describes the corrected patch. Recalculate from the
        # actual clipped patch so the critic/probes see matching values.
        normalized = torch.asinh(
            (patch - patch.mean(dim=(2, 3), keepdim=True)) / self.patch_deviation_divisor
        )
        return patch, normalized, drift
