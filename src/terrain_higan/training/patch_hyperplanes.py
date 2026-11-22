"""Random patch projections, optional z-level calibration, and rank losses.

RandomHyperplanes projects caller-normalized patches without changing their
scale. PatchHyperplanes adds z-level input normalization and real-batch projection
standardization for the trainers that already use that weighting.
"""

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.dataset_stats import TERRAIN_STATS, load_elevation_normalization
from terrain_higan.etopo.normalization import asinh_patch_deviations


class RandomHyperplanes(nn.Module):
    """Project caller-normalized scalar patches; refresh before scoring a batch."""

    def __init__(self, *, patch_size: int, count: int = 16) -> None:
        super().__init__()
        self.register_buffer("directions", torch.zeros(count, patch_size**2))

    @torch.no_grad()
    def refresh(self) -> None:
        self.directions.copy_(F.normalize(torch.randn_like(self.directions), dim=1))

    def forward(self, normalized_patches: torch.Tensor) -> torch.Tensor:
        return normalized_patches.flatten(1) @ self.directions.T


class PatchHyperplanes(RandomHyperplanes):
    """Nontrainable projections of canonical asinh inputs, not raw elevations."""

    def __init__(self, *, z_level: int, patch_size: int, count: int = 16) -> None:
        super().__init__(patch_size=patch_size, count=count)
        self.stats = TERRAIN_STATS[z_level]
        self.normalization = load_elevation_normalization()
        # Preserve the existing constructor's one random draw and flat buffer
        # names so training seeds and saved probe state remain compatible.
        super().refresh()
        self.register_buffer("projection_means", torch.zeros(count))
        self.register_buffer("projection_stds", torch.ones(count))
        self.register_buffer("patch_deviation_divisor",
                             torch.tensor(self.stats.patch_deviation_divisor))

    def normalize(self, patches: torch.Tensor) -> torch.Tensor:
        return asinh_patch_deviations(patches, self.patch_deviation_divisor)[0]

    def forward(self, normalized_patches: torch.Tensor) -> torch.Tensor:
        projected = super().forward(normalized_patches)
        return (projected - self.projection_means) / self.projection_stds

    @torch.no_grad()
    def refresh(self, real_normalized: torch.Tensor) -> None:
        """Draw one set of unit directions and calibrate it on this real batch.

        Call once before scoring both populations. The std floor keeps flat or
        nearly flat real projections finite without changing patch preprocessing.
        """
        super().refresh()
        projections = super().forward(real_normalized)
        variance, means = torch.var_mean(projections, dim=0, correction=0)
        self.projection_means.copy_(means)
        self.projection_stds.copy_(variance.sqrt().clamp_min(1e-4))


def sorted_hyperplane_loss(generated_scores: torch.Tensor, real_scores: torch.Tensor) -> torch.Tensor:
    """Match independent probe distributions by rank across equal-sized batches."""
    if generated_scores.shape != real_scores.shape:
        raise ValueError("Real and generated probe score shapes must agree")
    return F.mse_loss(generated_scores.sort(dim=0).values, real_scores.detach().sort(dim=0).values)
