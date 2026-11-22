"""Shared elevation-conditioned spatial patch critic."""

import torch
from torch import nn

from terrain_higan.models import deep_conv2d, parse_conv2d_layer_spec
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d


CRITIC_LAYER_SPECS_BY_PATCH_SIZE = {
    3: "c32/k3 c128/k1 c64/k1 c16/k1 c4/k1 c1/k1",
    4: "c32/k3 c128/k2 c64/k1 c16/k1 c4/k1 c1/k1",
    6: "c32/k3 c128/k2/s2 c64/k2 c16/k1 c4/k1 c1/k1",
    8: "c32/k3 c128/k2/s2 c64/k3 c16/k1 c4/k1 c1/k1",
    10: "c32/k3 c128/k2/s2 c256/k3 c64/k2 c16/k1 c4/k1 c1/k1",
}


class PatchCritic(nn.Module):
    """Score normalized residual patches with elevation-conditioned convolutions."""

    def __init__(self, layer_specs: str) -> None:
        super().__init__()
        first_spec, *remaining_specs = layer_specs.split()
        first_channels, first_kernel, first_stride, first_dilation = parse_conv2d_layer_spec(first_spec)
        self.first_layer = ContextAwareConv2d(
            1, first_channels, context_channels=1, kernel_size=first_kernel,
            stride=first_stride, dilation=first_dilation,
        )
        # Keep all score channels from the configured tail. Only remove the
        # last activation, leaving each critic score unrestricted.
        self.network = nn.Sequential(
            nn.LeakyReLU(),
            *deep_conv2d(first_channels, " ".join(remaining_specs), activation=nn.LeakyReLU)[:-1],
        )
        # Activate elevation conditioning from the start of training.
        nn.init.normal_(self.first_layer.linear.weight, std=0.02)
    def forward(self, normalized_patches: torch.Tensor, target_elevation: torch.Tensor) -> torch.Tensor:
        """Return [B, C*H*W] scores, preserving all configured output positions."""
        features = self.first_layer(normalized_patches, target_elevation)
        return self.network(features).flatten(start_dim=1)
