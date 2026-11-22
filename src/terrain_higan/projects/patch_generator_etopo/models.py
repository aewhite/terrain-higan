"""Mean-conditioned patches with learned sinh/asinh scaling and no clipping."""

import torch
from torch import nn

from terrain_higan.models.scaled_sinh import ScaledSinh
from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.patch_normalization import normalize_patch as normalize_patch
from terrain_higan.projects.patch_generator_etopo.config import MAX_Z_LEVEL, validate_generator_layout


class PatchGenerator(nn.Module):
    coordinates: torch.Tensor
    min_target_elevation: torch.Tensor
    max_target_elevation: torch.Tensor

    def __init__(
        self, *, z_level: int, patch_size: int,
        encoder_layer_specs: str, generator_layer_specs: str,
    ) -> None:
        super().__init__()
        self.z_level = z_level
        if not 0 <= z_level <= MAX_Z_LEVEL:
            raise ValueError(f"z_level must be in 0..{MAX_Z_LEVEL}")
        self.context_channels = validate_generator_layout(patch_size, encoder_layer_specs, generator_layer_specs)
        self.architecture = dict(
            patch_size=patch_size, encoder_layer_specs=encoder_layer_specs,
            generator_layer_specs=generator_layer_specs,
        )
        self.patch_size = patch_size
        self.noise_shape = (1, patch_size + 4, patch_size + 4)
        self.output_response = ScaledSinh()
        coordinates = torch.linspace(-2, 2, patch_size + 4)
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        # register_buffer assigns self.coordinates, saves it, and moves it with the model.
        self.register_buffer("coordinates", torch.stack((x, y)).unsqueeze(0))
        self.register_buffer("min_target_elevation", torch.tensor(torch.inf))
        self.register_buffer("max_target_elevation", torch.tensor(-torch.inf))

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
        # Predict unrestricted inputs to the learned output response.
        self.convolutions = nn.Sequential(
            nn.LeakyReLU(),
            *deep_conv2d(channels, " ".join(remaining_specs), activation=nn.LeakyReLU)[:-1],
        )
        self.output_log_scale = nn.Linear(self.context_channels + 1, 1)
        nn.init.zeros_(self.output_log_scale.weight)
        nn.init.zeros_(self.output_log_scale.bias)

    def forward(self, noise: torch.Tensor, target_elevation: torch.Tensor):
        """Return patches in eval mode and all generator outputs in training mode."""
        inputs = torch.cat((noise, self.coordinates.expand(noise.shape[0], -1, -1, -1)), dim=1)
        encoded = self.encoder(self.encoder_first_layer(inputs, target_elevation)).flatten(start_dim=1)
        context = torch.cat((encoded, target_elevation), dim=1)
        raw = self.convolutions(self.generator_first_layer(inputs, context))
        output_scale = self.output_log_scale(context).exp().reshape(-1, 1, 1, 1)
        deviations = output_scale * self.output_response(raw)
        drift = deviations.mean(dim=(2, 3), keepdim=True)
        patch = deviations - drift + target_elevation.reshape(-1, 1, 1, 1)
        if self.training:
            minimum, maximum = torch.aminmax(target_elevation.detach())
            self.min_target_elevation.copy_(torch.minimum(self.min_target_elevation, minimum))
            self.max_target_elevation.copy_(torch.maximum(self.max_target_elevation, maximum))
            asinh_patch, mean, log_std = normalize_patch(patch)
            return patch, asinh_patch, drift, raw, output_scale, mean, log_std
        return patch


class PatchCritic(nn.Module):
    """Score local asinh patches conditioned on their mean and log standard deviation."""

    def __init__(self, layer_specs: str) -> None:
        super().__init__()
        first_spec, *tail_specs = layer_specs.split()
        channels, kernel, stride, dilation = parse_conv2d_layer_spec(first_spec)
        self.first_layer = ContextAwareConv2d(
            1, channels, context_channels=2, kernel_size=kernel, stride=stride,
            dilation=dilation, activation=nn.LeakyReLU,
        )
        self.network = deep_conv2d(channels, " ".join(tail_specs), activation=nn.LeakyReLU)[:-1]
        nn.init.normal_(self.first_layer.linear.weight, std=0.02)

    def forward(self, asinh_patches: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        context = torch.cat((mean, log_std), dim=1)
        return self.network(self.first_layer(asinh_patches, context)).flatten(1)
