from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from terrain_higan.etopo.patch_mean_pdf import DEFAULT_GRID_SIZE, fit_patch_mean_pdf

HISTOGRAM_CHUNK_VALUES = 4_194_304

@dataclass
class Moments:
    count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None

    def update(self, values: torch.Tensor) -> None:
        if not values.numel():
            return
        minimum, maximum = torch.aminmax(values)
        self.merge(Moments(values.numel(), minimum.item(), maximum.item(), values.double().mean().item()))

    def merge(self, other: Moments) -> None:
        if not other.count:
            return
        if not self.count:
            self.count, self.minimum, self.maximum, self.mean = (
                other.count, other.minimum, other.maximum, other.mean,
            )
            return
        count = self.count + other.count
        self.mean += (other.mean - self.mean) * other.count / count
        self.count = count
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)


@dataclass
class Histogram:
    edges: np.ndarray
    counts: np.ndarray
    below_range: int = 0
    above_range: int = 0

    @classmethod
    def empty(cls, edges: np.ndarray) -> Histogram:
        return cls(edges.copy(), np.zeros(len(edges) - 1, dtype=np.int64))

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().flatten()
        edges = torch.as_tensor(self.edges, device=values.device)
        # Calibration samples can contain 200 million pixels; bound the index buffers.
        for chunk in values.split(HISTOGRAM_CHUNK_VALUES):
            chunk = chunk.double()
            indices = (torch.bucketize(chunk, edges, right=True) - 1).clamp(0, len(self.counts) - 1)
            self.counts += torch.bincount(indices, minlength=len(self.counts)).cpu().numpy()
            self.below_range += int((chunk < edges[0]).sum().item())
            self.above_range += int((chunk > edges[-1]).sum().item())

    def merge(self, other: Histogram) -> None:
        if not np.array_equal(self.edges, other.edges):
            raise ValueError("Cannot merge histograms with different bin edges")
        self.counts += other.counts
        self.below_range += other.below_range
        self.above_range += other.above_range


@dataclass
class Distribution:
    moments: Moments
    histogram: Histogram

    @classmethod
    def empty(cls, edges: np.ndarray) -> Distribution:
        return cls(Moments(), Histogram.empty(edges))

    def update(self, values: torch.Tensor) -> None:
        self.moments.update(values)
        self.histogram.update(values)

    def merge(self, other: Distribution) -> None:
        self.moments.merge(other.moments)
        self.histogram.merge(other.histogram)


@dataclass
class PatchMeanAnalysis:
    distribution: Distribution
    pdf: torch.Tensor


def _sample_distribution(values: torch.Tensor) -> Distribution:
    moments = Moments()
    moments.update(values)
    if moments.minimum == moments.maximum:
        radius = max(0.5, abs(moments.minimum) * 1e-6)
        edges = np.linspace(moments.minimum - radius, moments.maximum + radius, 257)
    else:
        edges = np.linspace(moments.minimum, moments.maximum, 257)
    histogram = Histogram.empty(edges)
    histogram.update(values)
    return Distribution(moments, histogram)


@torch.inference_mode()
def analyze_patch_means(
    patch_means: torch.Tensor, *, grid_size: int = DEFAULT_GRID_SIZE,
) -> PatchMeanAnalysis:
    """Fit already-normalized means; reusable for generated input-map crops."""
    if not patch_means.numel():
        raise ValueError("Patch-mean analysis needs at least one sample")
    return PatchMeanAnalysis(
        _sample_distribution(patch_means), fit_patch_mean_pdf(patch_means, grid_size=grid_size).cpu(),
    )
