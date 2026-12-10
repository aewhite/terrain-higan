"""Random patch projections, optional real-batch standardization, and rank losses."""

import torch
from torch import nn
from torch.nn import functional as F


class RandomHyperplanes(nn.Module):
    """Project caller-provided patch features; refresh before scoring a batch."""

    def __init__(self, *, patch_size: int, channels: int = 1, count: int = 16) -> None:
        super().__init__()
        self.register_buffer("directions", torch.zeros(count, channels * patch_size**2))

    @torch.no_grad()
    def refresh(self) -> None:
        self.directions.copy_(F.normalize(torch.randn_like(self.directions), dim=1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features.flatten(1) @ self.directions.T


class StandardizedHyperplanes(RandomHyperplanes):
    """Standardize projections using the current real batch."""

    def __init__(self, *, patch_size: int, channels: int = 1, count: int = 16) -> None:
        super().__init__(patch_size=patch_size, channels=channels, count=count)
        self.register_buffer("projection_means", torch.zeros(count))
        self.register_buffer("projection_stds", torch.ones(count))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = super().forward(features)
        return (projected - self.projection_means) / self.projection_stds

    @torch.no_grad()
    def refresh(self, real_features: torch.Tensor) -> None:
        """Draw one set of unit directions and calibrate it on this real batch.

        Call once before scoring both populations. The std floor keeps flat or
        nearly flat real projections finite without changing patch preprocessing.
        """
        super().refresh()
        projections = super().forward(real_features)
        variance, means = torch.var_mean(projections, dim=0, correction=0)
        self.projection_means.copy_(means)
        self.projection_stds.copy_(variance.sqrt().clamp_min(1e-4))


def sorted_hyperplane_loss(generated_scores: torch.Tensor, real_scores: torch.Tensor) -> torch.Tensor:
    """Match independent probe distributions by rank across equal-sized batches."""
    if generated_scores.shape != real_scores.shape:
        raise ValueError("Real and generated probe score shapes must agree")
    return F.mse_loss(generated_scores.sort(dim=0).values, real_scores.detach().sort(dim=0).values)
