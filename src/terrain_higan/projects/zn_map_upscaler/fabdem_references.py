"""Match measured patches to generated parents and sample refiner fallbacks."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.patch_mean_pdf import save_patch_mean_pdf
from terrain_higan.projects.zn_map_upscaler.analyze_input_maps import _sample_patch_means
from terrain_higan.projects.zn_map_upscaler.profiling import profile_range
from terrain_higan.projects.zn_map_upscaler.stages import select_reference_parents
from terrain_higan.training.real_patches import random_rotate_and_flip
from terrain_higan.visualization.distributions import _pyplot


def _random_band_order(bands: torch.Tensor) -> torch.Tensor:
    # One integer sort groups the bands and randomizes the order within each band.
    key_range = 1 << 31
    priority = torch.randint(key_range, bands.shape, device=bands.device)
    return (bands * key_range + priority).argsort()


def match_fabdem_bands(parent_bands: torch.Tensor, candidate_bands: torch.Tensor) -> torch.Tensor:
    """Return candidate indices in parent order, with -1 for each unmatched slot."""
    if candidate_bands.numel() == 0:
        return torch.full_like(parent_bands, -1)
    parents = _random_band_order(parent_bands)
    candidates = _random_band_order(candidate_bands)
    sorted_parents = parent_bands[parents]
    sorted_candidates = candidate_bands[candidates]
    parent_start = torch.searchsorted(sorted_parents, sorted_parents)
    rank = torch.arange(len(parents), device=parents.device) - parent_start
    first = torch.searchsorted(sorted_candidates, sorted_parents)
    end = torch.searchsorted(sorted_candidates, sorted_parents, right=True)
    positions = first + rank
    indices = candidates[positions.clamp_max(len(candidates) - 1)]
    matches = torch.where(positions < end, indices, -1)
    return torch.empty_like(matches).scatter_(0, parents, matches)


class FabdemReferencePatchesStage:
    def __init__(self, refiner, *, band_width_m, augment_real_patches=False):
        self.refiner = refiner.eval().requires_grad_(False)
        self.normalization = load_elevation_normalization()
        self.band_width_m = band_width_m
        self.augment_real_patches = augment_real_patches

    def bands(self, means: torch.Tensor) -> torch.Tensor:
        meters = means * self.normalization.std_m + self.normalization.mean_m
        return (meters / self.band_width_m + 0.5).floor().long()

    @torch.no_grad()
    def run(self, context):
        data = context.step_data
        parents = select_reference_parents(data, self.refiner.parent_size)
        candidates = data.candidate_patches
        with profile_range("references/match_fabdem"):
            parent_means = parents.mean(dim=(1, 2, 3))
            candidate_means = candidates.mean(dim=(1, 2, 3))
            parent_bands = self.bands(parent_means)
            candidate_bands = self.bands(candidate_means)
            matches = match_fabdem_bands(parent_bands, candidate_bands)
            data.fabdem_matched = matches >= 0
            data.reference_parent_bands = parent_bands
            data.fabdem_candidate_bands = candidate_bands
            references = candidates[matches.clamp_min(0)]
        with profile_range("references/z10_fallback"):
            misses = (~data.fabdem_matched).nonzero(as_tuple=True)[0]
            if misses.numel():
                noise = torch.randn(len(misses), *self.refiner.noise_shape, device=parents.device)
                references[misses] = self.refiner(parents[misses], parent_means[misses, None], noise)
        data.real_patches = random_rotate_and_flip(references) if self.augment_real_patches else references


class FabdemCoverage:
    """Count empirical support and matched parent roughness during calibration."""

    def __init__(self, stage: FabdemReferencePatchesStage, device: torch.device):
        self.stage = stage
        self.device = device
        self.radius = math.ceil(12_000 / stage.band_width_m)
        size = 2 * self.radius + 1
        self.selected = torch.zeros(size, device=device, dtype=torch.int64)
        self.candidates = torch.zeros_like(self.selected)
        self.matched = torch.zeros_like(self.selected)
        self.parent_std_sum = torch.zeros(size, device=device)
        self.fabdem_std_sum = torch.zeros_like(self.parent_std_sum)

    def _bins(self, bands):
        return (bands + self.radius).clamp(0, 2 * self.radius)

    def update(self, data, count: int):
        parent_bins = self._bins(data.reference_parent_bands[:count])
        candidate_bins = self._bins(data.fabdem_candidate_bands)
        mask = data.fabdem_matched[:count]
        self.selected.scatter_add_(0, parent_bins, torch.ones_like(parent_bins))
        self.candidates.scatter_add_(0, candidate_bins, torch.ones_like(candidate_bins))
        self.matched.scatter_add_(0, parent_bins, mask.long())
        parent_std = data.reference_input_patches[:count].std(dim=(1, 2, 3), correction=0)
        fabdem_std = F.avg_pool2d(data.real_patches[:count], 2).std(dim=(1, 2, 3), correction=0)
        self.parent_std_sum.scatter_add_(0, parent_bins, parent_std * mask)
        self.fabdem_std_sum.scatter_add_(0, parent_bins, fabdem_std * mask)

    def _uniform_counts(self, maps_dir: Path, level_name: str, seed: int) -> torch.Tensor:
        paths = sorted((maps_dir / level_name).glob("maps_*.npy"))
        if not paths:
            raise FileNotFoundError(f"No materialized map batches found in {maps_dir / level_name}")
        means, _ = _sample_patch_means(
            paths, patch_size=self.stage.refiner.parent_size, patches_per_map=1,
            random_generator=np.random.default_rng(seed),
        )
        bins = self._bins(self.stage.bands(torch.from_numpy(means).to(self.device)))
        return torch.zeros_like(self.selected).scatter_add_(0, bins, torch.ones_like(bins))

    def save(self, directory: Path, maps_dir: Path, predecessor: str, *, seed: int):
        directory.mkdir(parents=True, exist_ok=True)
        z10 = self._uniform_counts(maps_dir, "z10", seed)
        immediate = z10 if predecessor == "z10" else self._uniform_counts(maps_dir, predecessor, seed)
        width = self.stage.band_width_m
        norm = self.stage.normalization
        centers_m = torch.arange(-self.radius, self.radius + 1) * width
        centers = (centers_m - norm.mean_m) / norm.std_m
        populations = {
            "z10_uniform_parents": z10.cpu(),
            "predecessor_uniform_parents": immediate.cpu(),
            "selected_parents": self.selected.cpu(),
            "fabdem_candidates": self.candidates.cpu(),
        }
        for name, counts in populations.items():
            density = counts / (counts.sum() * width / norm.std_m)
            save_patch_mean_pdf(torch.stack((centers, density)), directory / f"{name}_patch_mean_pdf.pt")
        selected = populations["selected_parents"]
        matched = self.matched.cpu()
        match_rate = matched / selected.clamp_min(1)
        parent_std_m = self.parent_std_sum.cpu() / matched.clamp_min(1) * norm.std_m
        fabdem_std_m = self.fabdem_std_sum.cpu() / matched.clamp_min(1) * norm.std_m
        document = dict(
            band_width_m=width, band_centers_m=centers_m.tolist(), predecessor=predecessor,
            **{name: counts.tolist() for name, counts in populations.items()},
            fabdem_matches=matched.tolist(), refiner_fallbacks=(selected - matched).tolist(),
            matched_parent_std_m=parent_std_m.tolist(), matched_fabdem_parent_std_m=fabdem_std_m.tolist(),
        )
        (directory / "coverage.json").write_text(json.dumps(document, indent=2) + "\n")
        self._plot(directory / "coverage.png", centers_m, populations, match_rate, matched, parent_std_m, fabdem_std_m)
        print(f"Matched {matched.sum().item():,} / {selected.sum().item():,} calibration parents to FABDEM. "
              f"Saved coverage to {directory}")

    @staticmethod
    def _plot(path, centers, populations, match_rate, matched, parent_std, fabdem_std):
        plt = _pyplot()
        figure, (density_axis, match_axis, std_axis) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for name, counts in populations.items():
            if name == "predecessor_uniform_parents" and torch.equal(counts, populations["z10_uniform_parents"]):
                continue
            density_axis.plot(centers, counts / counts.sum(), label=name.replace("_", " "))
        density_axis.set_ylabel("Fraction per band")
        density_axis.legend()
        selected = populations["selected_parents"] > 0
        match_axis.scatter(centers[selected], match_rate[selected], s=8)
        match_axis.set_ylabel("FABDEM match fraction")
        matched = matched > 0
        std_axis.plot(centers[matched], parent_std[matched], label="Generated parents")
        std_axis.plot(centers[matched], fabdem_std[matched], label="FABDEM parents")
        std_axis.set_ylabel("Mean patch standard deviation (m)")
        std_axis.set_xlabel("Patch mean elevation (m)")
        std_axis.legend()
        figure.tight_layout()
        figure.savefig(path, dpi=150)
        plt.close(figure)
