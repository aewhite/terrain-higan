"""Patch-standardized stochastic refinement with exact parent averages."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models import deep_conv2d
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.patch_normalization import normalize_with_stats, patch_std_mean
from terrain_higan.models.scaled_sinh import ScaledSinh


GENERATOR_LAYER_SPECS = "c128/k3 c64/k2 c16/k1 c4/k1 c1/k1"
CONTEXT_LAYER_SPECS = "c128/k3 c64/k3 c32/k1"
CRITIC_LAYER_SPECS = "c64/k2/s2 c16/k3 c4/k2 c1/k1"


def expand_parent(parent):
    return parent.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def center_blocks(residual):
    return residual - expand_parent(F.avg_pool2d(residual, 2))


def patch_std(parent):
    return parent.std(dim=(2, 3), correction=0, keepdim=True)


class ParentInputs(NamedTuple):
    patch: torch.Tensor
    normalized: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    log_std: torch.Tensor


def prepare_parent(parent, std, mean):
    normalized, log_std = normalize_with_stats(parent, std, mean)
    return ParentInputs(parent, normalized, mean.flatten(1), std, log_std)


class PatchRefiner(nn.Module):
    """Parent [B,1,5,5], mean [B,1], noise [B,9,5,5] -> [B,1,10,10]."""

    noise_shape = (9, 5, 5)

    def __init__(self):
        super().__init__()
        self.noise_shuffle = nn.PixelShuffle(3)
        self.context_encoder = deep_conv2d(10, CONTEXT_LAYER_SPECS, activation=nn.LeakyReLU)
        self.context_projection = deep_conv2d(34, "c16/k1", activation=nn.LeakyReLU)
        axis = torch.linspace(-1, 1, 15)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y))[None])
        self.first = ContextAwareConv2d(4, 256, 16, kernel_size=3, activation=nn.LeakyReLU)
        # Valid convolutions shrink the 15x15 grid to 10x10.
        self.network = deep_conv2d(256, GENERATOR_LAYER_SPECS, activation=nn.LeakyReLU)[:-1]
        self.output_response = ScaledSinh()
        self.output_log_scale = nn.Linear(16 + 2, 1)
        nn.init.zeros_(self.output_log_scale.weight)
        nn.init.zeros_(self.output_log_scale.bias)

    def forward(self, parent, mean_context, noise):
        prepared = prepare_parent(parent, patch_std(parent), mean_context)
        refined, _ = self.forward_prepared(prepared, noise)
        return refined

    def forward_prepared(self, parent, noise):
        encoded = self.context_encoder(torch.cat((parent.normalized, noise), dim=1))
        scalar_context = torch.cat((parent.mean, parent.log_std), dim=1)
        context = self.context_projection(torch.cat((encoded, scalar_context[:, :, None, None]), dim=1)).flatten(1)
        terrain = F.interpolate(parent.normalized, scale_factor=3, mode="nearest")
        coordinates = self.coordinates.expand(parent.patch.shape[0], -1, -1, -1)
        inputs = torch.cat((terrain, self.noise_shuffle(noise), coordinates), dim=1)
        raw = self.network(self.first(inputs, context))
        scale_context = torch.cat((context, scalar_context), dim=1)
        scale = self.output_log_scale(scale_context).exp().reshape(-1, 1, 1, 1)
        residual = center_blocks(self.output_response(raw) * scale)
        return expand_parent(parent.patch) + residual * parent.std, raw


@torch.no_grad()
def frozen_refinement(refiner, parents, *, noise=None):
    """Refine nonflat parents with independent noise and expand flat parents."""
    parents = parents.detach()
    references = expand_parent(parents)
    std, mean = patch_std_mean(parents)
    valid = std.flatten() > 0
    if valid.any():
        selected = parents[valid]
        selected_noise = (torch.randn(len(selected), *refiner.noise_shape, device=parents.device)
                          if noise is None else noise[valid])
        if isinstance(refiner, PatchRefiner):
            prepared = prepare_parent(selected, std[valid], mean[valid])
            references[valid], _ = refiner.forward_prepared(prepared, selected_noise)
        else:
            references[valid] = refiner(selected, mean[valid].flatten(1), selected_noise)
    return references


class PatchCritic(nn.Module):
    """Score independently normalized candidates and parents with both sets of statistics."""

    def __init__(self):
        super().__init__()
        self.first = ContextAwareConv2d(2, 128, 4, kernel_size=3, activation=nn.LeakyReLU)
        self.tail = deep_conv2d(128, CRITIC_LAYER_SPECS, activation=nn.LeakyReLU)[:-1]

    def forward(self, candidate, parent, mean, log_std, parent_mean, parent_log_std):
        inputs = torch.cat((candidate, expand_parent(parent)), dim=1)
        context = torch.cat((mean, log_std, parent_mean, parent_log_std), dim=1)
        return self.tail(self.first(inputs, context)).flatten(1)
