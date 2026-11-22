"""Context-conditioned, mean-preserving z10 patch conversion."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models.builders import deep_conv2d
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d


class PatchConverter(nn.Module):
    """Consume/return global z0-normalized (B, 1, 10, 10) elevation patches.

    Input/output scales are fixed dataset multipliers for asinh(x*s). Raw
    network output is signed and compared directly to its normalized input.
    Training returns (patch, difference_loss); evaluation returns the patch.
    """

    def __init__(self, input_scale: float, output_scale: float):
        super().__init__()
        if not all(math.isfinite(s) and s > 0 for s in (input_scale, output_scale)):
            raise ValueError("Asinh scales must be finite and positive")
        self.register_buffer("input_scale", torch.tensor(input_scale, dtype=torch.float32))
        self.register_buffer("output_scale", torch.tensor(output_scale, dtype=torch.float32))
        self.context_builder = nn.Sequential(
            *deep_conv2d(1, "c128/k3 c64/k2/s2 c32/k4",
                         activation=nn.LeakyReLU),
            nn.Flatten(),
        )
        self.context_mean = nn.Sequential(nn.Linear(33, 32), nn.LeakyReLU())
        self.context_conv = ContextAwareConv2d(3, 128, 32, 4, activation=nn.LeakyReLU)
        self.output_builder = deep_conv2d(128, "c64/k3/d2 c16/k4", activation=nn.LeakyReLU)
        self.finalizer = deep_conv2d(17, "c4/k1 c1/k1", activation=nn.LeakyReLU)[:-1]
        axis = torch.linspace(-1, 1, 20)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((xx, yy))[None])

    def network_output(self, normalized, mean):
        context = self.context_builder(normalized)
        context = self.context_mean(torch.cat((context, mean.flatten(1)), dim=1))
        enlarged = F.interpolate(normalized, size=(20, 20), mode="nearest")
        coordinates = self.coordinates.expand(len(normalized), -1, -1, -1)
        features = self.context_conv(torch.cat((enlarged, coordinates), dim=1), context)
        features = self.output_builder(features)
        return self.finalizer(torch.cat((features, normalized), dim=1))

    def forward(self, patches):
        mean = patches.mean(dim=(-2, -1), keepdim=True)
        normalized = torch.asinh((patches - mean) * self.input_scale)
        raw_output = self.network_output(normalized, mean)
        # Preserve small decoded variations when adding the larger patch mean.
        # Learned convolutions and the internal difference loss remain float32.
        deviations = torch.sinh(raw_output.double()) / self.output_scale.double()
        output = mean.double() + (deviations - deviations.mean(dim=(-2, -1), keepdim=True))
        if self.training:
            return output, F.mse_loss(raw_output, normalized)
        return output
