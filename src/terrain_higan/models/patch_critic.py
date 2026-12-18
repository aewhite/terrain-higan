import math

import torch
from torch import nn
from torch.nn import functional as F

from .builders import deep_conv2d
from .cardinal_differences import CardinalDifferences


CRITIC_PATCH_CHANNELS = 5


class CriticPatchFeatures(nn.Module):
    """Encode z0-normalized elevation and calibrated target-grid differences."""

    def __init__(self, divisor: float) -> None:
        super().__init__()
        if not math.isfinite(divisor) or divisor <= 0:
            raise ValueError("Critic difference asinh divisor must be positive and finite")
        self.differences = CardinalDifferences()
        self.register_buffer("divisor", torch.tensor(divisor, dtype=torch.float32))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        padded = F.pad(patches, (1, 1, 1, 1), mode="replicate")
        differences = (self.differences(padded) / self.divisor).asinh()
        return torch.cat((patches, differences), dim=1)


class PatchCritic(nn.Module):
    """Score elevation and its four calibrated cardinal differences."""

    def __init__(self, layer_specs: str) -> None:
        super().__init__()
        self.network = deep_conv2d(CRITIC_PATCH_CHANNELS, layer_specs)[:-1]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).flatten(1)
