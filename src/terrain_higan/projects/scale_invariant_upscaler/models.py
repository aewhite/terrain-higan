"""Mean-preserving reconstruction with unconstrained residual variation."""

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models import deep_conv2d
from terrain_higan.models.patch_critic import CRITIC_LAYER_SPECS_BY_PATCH_SIZE


STD_EPSILON = 1e-12


def patch_moments(patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Population moments, with finite std gradients even for exactly flat patches."""
    return patches.mean(dim=(2, 3), keepdim=True), patches.std(dim=(2, 3), correction=0, keepdim=True)


def normalize_patches(patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean, std = patch_moments(patches)
    return (patches - mean) / std.clamp_min(STD_EPSILON), mean, std


class ScaleInvariantUpscaler(nn.Module):
    noise_shape = (1, 15, 15)

    def __init__(self) -> None:
        super().__init__()
        self.architecture = {}
        # Losslessly pack 15x15 noise into nine 5x5 channels, then encode it
        # together with terrain: 5 -> 3 -> 1, followed by a 128 -> 32 k1 layer.
        self.noise_pack = nn.PixelUnshuffle(3)
        self.context_encoder_first = ContextAwareConv2d(10, 64, context_channels=1, kernel_size=3)
        self.context_encoder = nn.Sequential(
            nn.LeakyReLU(), *deep_conv2d(64, "c128/k3 c32/k1"),
        )
        axis = torch.linspace(-2, 2, 15)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y))[None])
        # 15 -> 13 -> 11 -> 10. All channel decreases use k1 and are <=4x.
        self.decoder_first = ContextAwareConv2d(4, 64, context_channels=32, kernel_size=3)
        self.decoder_tail = nn.Sequential(
            nn.LeakyReLU(), *deep_conv2d(64, "c64/k3 c16/k1 c16/k2 c4/k1 c1/k1")[:-1],
        )
        # Activate mean/context conditioning from the first optimization step.
        nn.init.normal_(self.context_encoder_first.linear.weight, std=0.02)
        nn.init.normal_(self.decoder_first.linear.weight, std=0.02)

    def predict_residuals(self, normalized: torch.Tensor, mean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Predict zero-mean normalized-space residuals; std never enters this path."""
        context_inputs = torch.cat((normalized, self.noise_pack(noise)), dim=1)
        context = self.context_encoder(self.context_encoder_first(context_inputs, mean.flatten(1))).flatten(1)
        local = torch.cat((F.interpolate(normalized, scale_factor=3, mode="nearest"),
                           noise, self.coordinates.expand(normalized.shape[0], -1, -1, -1)), dim=1)
        residual = self.decoder_tail(self.decoder_first(local, context))
        return residual - residual.mean(dim=(2, 3), keepdim=True)

    def forward(self, patches: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_residuals(patches, noise)
        return output

    def forward_with_residuals(
        self, patches: torch.Tensor, noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expose centered residuals to training diagnostics from one forward pass."""
        normalized, mean, std = normalize_patches(patches)
        residual = self.predict_residuals(normalized, mean, noise)
        # Use the original elevations for the baseline, avoiding a normalization
        # round trip even for variation below the denominator's epsilon floor.
        output = F.interpolate(patches, scale_factor=2, mode="nearest") + residual * std
        return output, residual


class PatchCritic(nn.Module):
    """Predict whether the first member of a matched patch pair is the real one."""

    def __init__(self) -> None:
        super().__init__()
        self.first = ContextAwareConv2d(2, 128, context_channels=4, kernel_size=3)
        tail = " ".join(CRITIC_LAYER_SPECS_BY_PATCH_SIZE[10].split()[1:])
        self.network = nn.Sequential(nn.LeakyReLU(), *deep_conv2d(128, tail, activation=nn.LeakyReLU)[:-1])
        nn.init.normal_(self.first.linear.weight, std=0.02)

    def forward(self, normalized: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        # Keep slot order and gradients; the floor makes flat-patch logs finite.
        log_std = std.clamp_min(STD_EPSILON).log()
        context = torch.cat((mean.flatten(1), log_std.flatten(1)), dim=1)
        return self.network(self.first(normalized, context)).flatten(1)


class PatchHyperplanes(nn.Module):
    """Raw projections of patch-standardized inputs onto random unit directions."""

    def __init__(self, count: int = 16) -> None:
        super().__init__()
        self.register_buffer("directions", torch.zeros(count, 100))

    @torch.no_grad()
    def refresh(self) -> None:
        self.directions.copy_(F.normalize(torch.randn_like(self.directions), dim=1))

    def forward(self, normalized: torch.Tensor) -> torch.Tensor:
        return normalized.flatten(1) @ self.directions.T


def parent_mean_errors(output: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Measure each parent error in that input patch's population-std units."""
    inputs = inputs.detach()
    std = inputs.std(dim=(2, 3), correction=0, keepdim=True).clamp_min(STD_EPSILON)
    return (F.avg_pool2d(output, 2) - inputs) / std


def parent_mean_loss(output: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return parent_mean_errors(output, inputs).square().mean()
