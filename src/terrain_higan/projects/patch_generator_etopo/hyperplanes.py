"""Use analysis-exported hyperplanes as a fixed patch-distribution objective.

This module loads calibration into nontrainable buffers and compares sorted
real/generated probe scores. It accepts canonical asinh inputs, preserving
generator gradients without importing the analysis script or refitting probes.
"""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.etopo.normalization import ELEVATION_MEAN_M, ELEVATION_STD_M


class PatchHyperplanes(nn.Module):
    """Frozen calibrated projections of canonical asinh inputs, not raw elevations."""

    def __init__(self, artifact: dict, *, z_level: int, patch_size: int) -> None:
        super().__init__()
        if artifact["format_version"] != 1 or artifact["preprocessing"] != "asinh_patch_deviations":
            raise ValueError("Unsupported patch hyperplane export format")
        if artifact["z_level"] != z_level or artifact["patch_shape"] != [1, patch_size, patch_size]:
            raise ValueError("Hyperplane level/patch shape does not match the training level")
        if (artifact["elevation_mean_m"], artifact["elevation_std_m"]) != (ELEVATION_MEAN_M, ELEVATION_STD_M):
            raise ValueError("Hyperplane elevation normalization differs from the dataset loader")
        divisor = artifact["patch_deviation_divisor"]
        if not math.isfinite(divisor) or divisor <= 0:
            raise ValueError("Hyperplane patch-deviation divisor must be finite and positive")
        count = artifact["hyperplane_count"]
        for name, shape in (("directions", (count, patch_size**2)),
                            ("projection_means", (count,)), ("projection_stds", (count,))):
            value = artifact[name]
            if count <= 0 or tuple(value.shape) != shape or not torch.isfinite(value).all().item():
                raise ValueError(f"Invalid hyperplane {name}")
            self.register_buffer(name, value.detach().clone().float())
        if not (self.projection_stds > 0).all().item():
            raise ValueError("Hyperplane projection stds must be positive")
        self.register_buffer("patch_deviation_divisor", torch.tensor(divisor))

    @classmethod
    def load(cls, path: Path, *, z_level: int, patch_size: int) -> "PatchHyperplanes":
        return cls(torch.load(path, map_location="cpu", weights_only=True), z_level=z_level, patch_size=patch_size)

    def normalize(self, patches: torch.Tensor) -> torch.Tensor:
        return torch.asinh(
            (patches - patches.mean(dim=(2, 3), keepdim=True)) / self.patch_deviation_divisor
        )

    def forward(self, normalized_patches: torch.Tensor) -> torch.Tensor:
        projected = normalized_patches.flatten(1) @ self.directions.T
        return (projected - self.projection_means) / self.projection_stds


def sorted_hyperplane_loss(generated_scores: torch.Tensor, real_scores: torch.Tensor) -> torch.Tensor:
    """Match independent probe distributions by rank across equal-sized batches."""
    if generated_scores.shape != real_scores.shape:
        raise ValueError("Real and generated probe score shapes must agree")
    return F.mse_loss(generated_scores.sort(dim=0).values, real_scores.detach().sort(dim=0).values)
