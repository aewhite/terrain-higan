"""Patch-standardized stochastic refinement with exact parent averages."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models import deep_conv2d
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.models.zn_training_constants import PATCH_SIZES


def expand_parent(parent):
    return F.interpolate(parent, scale_factor=2, mode="nearest")


def center_blocks(residual):
    block_means = F.avg_pool2d(residual, 2)
    return residual - expand_parent(block_means), block_means


def patch_std(parent):
    return parent.std(dim=(2, 3), correction=0, keepdim=True)


class ParentInputs(NamedTuple):
    patch: torch.Tensor
    normalized: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    log_std: torch.Tensor


def prepare_parent(parent, std, mean):
    nonflat = std > 0
    normalized = torch.where(nonflat, (parent - mean.reshape(-1, 1, 1, 1)) / torch.where(nonflat, std, 1), 0)
    log_std = torch.where(nonflat, std, torch.finfo(std.dtype).eps).log().flatten(1)
    return ParentInputs(parent, normalized, mean.flatten(1), std, log_std)


class PatchRefiner(nn.Module):
    """Refine a parent grid by 2× and expose residuals and block corrections during training."""

    def __init__(self, z_level=10, *, residual_vs=1.0, residual_vh=1.0):
        super().__init__()
        if not 1 <= z_level <= 10:
            raise ValueError("Patch refiner zoom must be between 1 and 10")
        self.z_level = z_level
        self.patch_size = PATCH_SIZES[z_level]
        self.parent_size = parent_size = self.patch_size // 2
        self.noise_shape = (9, parent_size, parent_size)
        self.register_buffer("residual_vs", torch.tensor(residual_vs, dtype=torch.float64))
        self.register_buffer("residual_vh", torch.tensor(residual_vh, dtype=torch.float64))
        self.noise_shuffle = nn.PixelShuffle(3)
        first_context_kernel = min(3, parent_size)
        second_context_kernel = parent_size - first_context_kernel + 1
        self.context_layer_specs = f"c128/k{first_context_kernel} c64/k{second_context_kernel} c32/k1"
        self.context_encoder = deep_conv2d(10, self.context_layer_specs, activation=nn.LeakyReLU)
        self.context_projection = deep_conv2d(34, "c16/k1", activation=nn.LeakyReLU)
        axis = torch.linspace(-1, 1, 3 * parent_size)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y))[None])
        self.first = ContextAwareConv2d(4, 256, 16, kernel_size=3, activation=nn.LeakyReLU)
        # Valid convolutions shrink the 3× noise grid to the 2× child grid.
        first_decoder_kernel = min(3, parent_size - 1)
        second_decoder_kernel = parent_size - first_decoder_kernel
        self.generator_layer_specs = f"c128/k{first_decoder_kernel} c64/k{second_decoder_kernel} c16/k1 c4/k1 c1/k1"
        self.network = deep_conv2d(256, self.generator_layer_specs, activation=nn.LeakyReLU)[:-1]

    def forward(self, parent, mean_context, noise):
        prepared = prepare_parent(parent, patch_std(parent), mean_context)
        return self.forward_prepared(prepared, noise)

    def normalize_si_residual(self, residual):
        return self.residual_vs * torch.asinh(self.residual_vh * residual)

    def forward_prepared(self, parent, noise, *, return_linear_residual=False):
        structure = parent.normalized.to(noise)
        encoded = self.context_encoder(torch.cat((structure, noise), dim=1))
        scalar_context = torch.cat((parent.mean, parent.log_std), dim=1).to(noise)
        context = self.context_projection(torch.cat((encoded, scalar_context[:, :, None, None]), dim=1)).flatten(1)
        terrain = F.interpolate(structure, scale_factor=3, mode="nearest")
        coordinates = self.coordinates.expand(parent.patch.shape[0], -1, -1, -1)
        inputs = torch.cat((terrain, self.noise_shuffle(noise), coordinates), dim=1)
        prediction = self.network(self.first(inputs, context))
        prediction = torch.where(parent.std > 0, prediction, 0)
        si_residual, block_means = center_blocks(torch.sinh(prediction / self.residual_vs) / self.residual_vh)
        refined = expand_parent(parent.patch) + si_residual * parent.std
        if self.training:
            residual = si_residual if return_linear_residual else self.normalize_si_residual(si_residual)
            return refined, residual, block_means
        return refined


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
        result = refiner(selected, mean[valid].flatten(1), selected_noise)
        references[valid] = result[0] if isinstance(result, tuple) else result
    return references


class PatchCritic(nn.Module):
    """Score calibrated SI residuals conditioned on the pooled patch."""

    def __init__(self, patch_size=10):
        super().__init__()
        self.first = ContextAwareConv2d(2, 64, 2, kernel_size=3, activation=nn.LeakyReLU)
        pooled_width = patch_size // 2 - 1
        first_kernel = min(3, pooled_width)
        second_kernel = pooled_width - first_kernel + 1
        layers = f"c128/k2/s2 c128/k{first_kernel} c32/k{second_kernel} c8/k1 c1/k1"
        self.tail = deep_conv2d(64, layers, activation=nn.LeakyReLU)[:-1]

    def forward(self, residual, structure, mean, log_std):
        inputs = torch.cat((residual, expand_parent(structure)), dim=1)
        context = torch.cat((mean, log_std), dim=1)
        return self.tail(self.first(inputs, context)).flatten(1)
