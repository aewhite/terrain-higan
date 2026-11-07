"""Define the mean-conditioned patch generator and its conditional critic.

The generator encodes spatial noise and coordinates into an elevation-conditioned
context vector, then conditions local convolutions on that vector and elevation.
It corrects the requested mean after inverse sinh, applies learned soft ranges, and
provides consistent elevation-space and asinh-space patches for training.
The critic keeps normalized residual patches spatial and conditions its first
convolution on target elevation. Critic convolutions and the context projection
use ordinary unnormalized weights, with an unrestricted final score convolution.
"""

import math

from terrain_higan.dataset_stats import load_elevation_normalization

import torch
from torch import nn

from terrain_higan.models.soft_clipper import SoftClipper
from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.models.patch_critic import PatchCritic
from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.projects.patch_generator_etopo.config import (
    DEFAULT_GENERATOR_LAYER_SPECS, ENCODER_LAYER_SPECS_BY_PATCH_SIZE, validate_generator_layout,
)


class PatchGenerator(nn.Module):
    coordinates: torch.Tensor

    def __init__(
        self, *, z_level: int, patch_size: int, patch_deviation_divisor: float, encoder_layer_specs: str | None = None,
        generator_layer_specs: str = DEFAULT_GENERATOR_LAYER_SPECS, stats=None, normalization=None,
    ) -> None:
        super().__init__()
        self.z_level = z_level
        self.stats = stats = TERRAIN_STATS[z_level] if stats is None else stats
        self.normalization = load_elevation_normalization() if normalization is None else normalization
        self.global_clipper = SoftClipper(stats.dataset_minimum_value, stats.dataset_maximum_value)
        self.residual_clipper = SoftClipper(-5., 5.)
        if not math.isfinite(patch_deviation_divisor) or patch_deviation_divisor <= 0:
            raise ValueError("patch_deviation_divisor must be finite and positive")
        if encoder_layer_specs is None:
            encoder_layer_specs = ENCODER_LAYER_SPECS_BY_PATCH_SIZE[patch_size]
        self.context_channels = validate_generator_layout(patch_size, encoder_layer_specs, generator_layer_specs)
        self.architecture = dict(
            patch_size=patch_size, encoder_layer_specs=encoder_layer_specs,
            generator_layer_specs=generator_layer_specs,
        )
        self.patch_size = patch_size
        self.noise_shape = (1, patch_size + 4, patch_size + 4)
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
        # Predict asinh deviations before learned soft compression.
        self.convolutions = nn.Sequential(
            nn.LeakyReLU(),
            *deep_conv2d(channels, " ".join(remaining_specs), activation=nn.LeakyReLU)[:-1],
        )

    def forward(
        self, noise: torch.Tensor, target_elevation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return elevation patch, canonical asinh patch, and removed mean drift.

        Noise is [B, 1, H+4, W+4], targets are [B, 1], patches are [B, 1, H, W],
        and drift is [B, 1, 1, 1] in shared z0-normalized elevation units.
        Drift retains gradients so training can penalize the discarded offset.
        Global compression after mean correction can shift the final mean.
        """
        inputs = torch.cat((noise, self.coordinates.expand(noise.shape[0], -1, -1, -1)), dim=1)
        encoded = self.encoder(self.encoder_first_layer(inputs, target_elevation)).flatten(start_dim=1)
        context = torch.cat((encoded, target_elevation), dim=1)
        features = self.generator_first_layer(inputs, context)
        normalized_output = self.convolutions(features)
        deviations = torch.sinh(self.residual_clipper(normalized_output)) * self.patch_deviation_divisor
        drift = deviations.mean(dim=(2, 3), keepdim=True)
        deviations = deviations - drift
        patch = self.global_clipper(deviations + target_elevation.reshape(-1, 1, 1, 1))
        # Centering after sinh changes the asinh representation: the raw network
        # output no longer describes the corrected patch. Recalculate from the
        # actual soft-compressed patch so the critic/probes see matching values.
        normalized = torch.asinh(
            (patch - patch.mean(dim=(2, 3), keepdim=True)) / self.patch_deviation_divisor
        )
        return patch, normalized, drift

    def clip_range_loss(self, real: torch.Tensor) -> torch.Tensor:
        residual = torch.asinh((real - real.mean((2, 3), keepdim=True)) / self.patch_deviation_divisor)
        return self.global_clipper.range_loss(real) + self.residual_clipper.range_loss(residual)
