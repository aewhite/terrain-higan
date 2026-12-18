"""Single-logit classifier with fixed upscaler-style structure calibration."""

import math

import torch
from torch import nn

from terrain_higan.models import deep_linear

from .config import PARENT_SIZE


class PatchRefinerRouter(nn.Module):
    def __init__(self, *, structure_vs: float, structure_vh: float):
        super().__init__()
        if not all(math.isfinite(value) and value > 0 for value in (structure_vs, structure_vh)):
            raise ValueError("Router structure scales must be positive and finite")
        self.register_buffer("structure_vs", torch.tensor(structure_vs, dtype=torch.float32))
        self.register_buffer("structure_vh", torch.tensor(structure_vh, dtype=torch.float32))
        self.network = deep_linear((1 + PARENT_SIZE**2, 12, 4, 1))[:-1]

    def features(self, patches):
        mean = patches.mean(dim=(2, 3), keepdim=True)
        structure = self.structure_vs * torch.asinh(self.structure_vh * (patches - mean))
        return torch.cat((mean.flatten(1), structure.flatten(1)), dim=1)

    def logits(self, patches):
        return self.network(self.features(patches)).squeeze(-1)

    def forward(self, patches):
        logits = self.logits(patches)
        return logits if self.training else logits.sigmoid()
