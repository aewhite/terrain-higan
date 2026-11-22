"""Local terrain generation and separate structural/conditional detail critics."""
import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models import deep_conv2d
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d


HALO = 8
NOISE_SIZE = 34
MAP_SIZE = 18
PATCH_SIZE = 10


def expand_parent(parent):
    return F.interpolate(parent, scale_factor=2, mode="nearest")


def normalize_deviation(deviation, *, sinh_scale, output_scale):
    """Invert G's transform with fixed scales and live terrain gradients."""
    return torch.asinh(deviation * (-output_scale.detach()).exp()) * (-sinh_scale.detach()).exp()


def denormalize_deviation(raw, *, sinh_scale, output_scale):
    """Decode with live G scales or detached scales for mean-bias correction."""
    return output_scale.exp() * torch.sinh(raw * sinh_scale.exp())


def centered_patch_inputs(patches, *, sinh_scale, output_scale):
    """Center a 5x5 or 10x10 patch in linear units, then apply G's inverse."""
    mean = patches.mean((2, 3), keepdim=True)
    return normalize_deviation(patches - mean, sinh_scale=sinh_scale, output_scale=output_scale), mean.flatten(1)


def detail_inputs(candidate, parent, *, sinh_scale, output_scale):
    """Live pooled residual with fixed parent conditioning in shared G units."""
    parent = parent.detach()
    mean = parent.mean((2, 3), keepdim=True)
    residual = candidate - expand_parent(F.avg_pool2d(candidate, 2))
    detail = normalize_deviation(residual, sinh_scale=sinh_scale, output_scale=output_scale)
    coarse = normalize_deviation(parent - mean, sinh_scale=sinh_scale, output_scale=output_scale)
    context = torch.cat((mean.flatten(1), coarse.std((2, 3), correction=0).log1p()), dim=1)
    return torch.cat((detail, expand_parent(coarse)), dim=1), context


class HighZoomGenerator(nn.Module):
    """A 17x17 receptive field: output size is noise size minus 16."""

    def __init__(self):
        super().__init__()
        self.architecture = {}
        self.sinh_scale = nn.Parameter(torch.zeros(()))
        self.output_scale = nn.Parameter(torch.zeros(()))
        self.first = ContextAwareConv2d(1, 32, 1, kernel_size=3, activation=nn.LeakyReLU)
        self.context = deep_conv2d(32, "c64/k3/d3 c128/k3/d2", activation=nn.LeakyReLU)
        self.final = deep_conv2d(129, "c64/k3 c16/k3 c4/k1 c1/k1", activation=nn.LeakyReLU)[:-1]

    def forward(self, noise, mean_context):
        terrain, _ = self.forward_with_raw(noise, mean_context)
        return terrain

    def forward_with_raw(self, noise, mean_context):
        """Expose unscaled predictions for the training-only unit-std target."""
        context = self.context(self.first(noise, mean_context))
        local_noise = noise[..., 6:-6, 6:-6]
        raw = self.final(torch.cat((context, local_noise), dim=1))
        deviation = denormalize_deviation(raw, sinh_scale=self.sinh_scale, output_scale=self.output_scale)
        return mean_context[:, :, None, None] + deviation, raw


class CoarseCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = ContextAwareConv2d(1, 64, 1, kernel_size=3, activation=nn.LeakyReLU)
        self.tail = deep_conv2d(64, "c32/k3 c8/k1 c1/k1", activation=nn.LeakyReLU)[:-1]

    def forward(self, patches, *, sinh_scale, output_scale):
        normalized, mean = centered_patch_inputs(patches, sinh_scale=sinh_scale, output_scale=output_scale)
        return self.tail(self.first(normalized, mean)).flatten(1)


class DetailCritic(nn.Module):
    """Generator-space residual/structure; context is mean/log1p(model std)."""

    def __init__(self):
        super().__init__()
        self.first = ContextAwareConv2d(2, 128, 2, kernel_size=3, activation=nn.LeakyReLU)
        self.tail = deep_conv2d(128, "c64/k2/s2 c16/k3 c4/k2 c1/k1", activation=nn.LeakyReLU)[:-1]

    def forward(self, candidate, parent, *, sinh_scale, output_scale):
        normalized, context = detail_inputs(candidate, parent, sinh_scale=sinh_scale, output_scale=output_scale)
        return self.tail(self.first(normalized, context)).flatten(1)
