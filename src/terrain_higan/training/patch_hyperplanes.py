"""Compare patch distributions using fresh, real-calibrated hyperplanes.

This module loads calibration into nontrainable buffers and compares sorted
real/generated probe scores. It accepts canonical asinh inputs, preserving
generator gradients. Training refreshes directions and projection moments each batch;
the level's disk calibration supplies the patch-deviation divisor.
"""

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.dataset_stats import TERRAIN_STATS, load_elevation_normalization
from terrain_higan.etopo.normalization import asinh_patch_deviations


class PatchHyperplanes(nn.Module):
    """Nontrainable projections of canonical asinh inputs, not raw elevations."""

    def __init__(self, *, z_level: int, patch_size: int, count: int = 16) -> None:
        super().__init__()
        self.stats = TERRAIN_STATS[z_level]
        self.normalization = load_elevation_normalization()
        self.register_buffer("directions", F.normalize(torch.randn(count, patch_size**2), dim=1))
        self.register_buffer("projection_means", torch.zeros(count))
        self.register_buffer("projection_stds", torch.ones(count))
        self.register_buffer("patch_deviation_divisor",
                             torch.tensor(self.stats.patch_deviation_divisor))

    def normalize(self, patches: torch.Tensor) -> torch.Tensor:
        return asinh_patch_deviations(patches, self.patch_deviation_divisor)[0]

    def forward(self, normalized_patches: torch.Tensor) -> torch.Tensor:
        projected = normalized_patches.flatten(1) @ self.directions.T
        return (projected - self.projection_means) / self.projection_stds

    @torch.no_grad()
    def refresh(self, real_normalized: torch.Tensor) -> None:
        """Draw one set of unit directions and calibrate it on this real batch.

        Call once before scoring both populations. The std floor keeps flat or
        nearly flat real projections finite without changing patch preprocessing.
        """
        directions = F.normalize(torch.randn_like(self.directions), dim=1)
        projections = real_normalized.flatten(1) @ directions.T
        variance, means = torch.var_mean(projections, dim=0, correction=0)
        self.directions.copy_(directions)
        self.projection_means.copy_(means)
        self.projection_stds.copy_(variance.sqrt().clamp_min(1e-4))


def sorted_hyperplane_loss(generated_scores: torch.Tensor, real_scores: torch.Tensor) -> torch.Tensor:
    """Match independent probe distributions by rank across equal-sized batches."""
    if generated_scores.shape != real_scores.shape:
        raise ValueError("Real and generated probe score shapes must agree")
    return F.mse_loss(generated_scores.sort(dim=0).values, real_scores.detach().sort(dim=0).values)
