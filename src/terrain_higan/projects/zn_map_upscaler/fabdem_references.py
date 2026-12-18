"""Match measured FABDEM and ETOPO patches to generated parents."""

import json
import math
from collections import deque
from heapq import heapify, heappop, heappush
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from terrain_higan.constants import MAX_ETOPO_PATCH_Z_LEVEL
from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.dataloader import _discover_shards, iter_raw_patch_batches
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.etopo.patch_mean_pdf import save_patch_mean_pdf
from terrain_higan.projects.zn_map_upscaler.analyze_input_maps import _sample_patch_means
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.profiling import profile_range
from terrain_higan.projects.zn_map_upscaler.stages import ZnUpscalerStepData, select_reference_parents
from terrain_higan.training import TrainingContext
from terrain_higan.training.patch_calibration import DEFAULT_BATCH_SIZE, ValueRange
from terrain_higan.training.real_patches import random_rotate_and_flip
from terrain_higan.visualization.distributions import _pyplot

REFERENCE_MATCH_SHORTLIST_SIZE = 8


def _shard_elevation_bounds(shards, patch_size, mean_minimum=-math.inf, mean_maximum=math.inf):
    minimum, maximum = math.inf, -math.inf
    for batch in iter_raw_patch_batches(shards, patch_size, DEFAULT_BATCH_SIZE):
        patches = batch.flatten(1).numpy()
        means = patches.mean(axis=1, dtype=np.float64)
        eligible = patches[(means >= mean_minimum) & (means <= mean_maximum)]
        if len(eligible):
            minimum = min(minimum, float(eligible.min()))
            maximum = max(maximum, float(eligible.max()))
    return minimum, maximum


def _fabdem_elevation_bounds(config):
    shards = _discover_shards(config.fabdem_base_dir, config.fabdem_reference_z_level, config.patch_size)
    metadata_path = shards[0].with_name("sampling.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    extrema = metadata.get("candidate_elevation_extrema_m")
    limit = config.fabdem_min_mean_m
    if extrema is None:
        return _shard_elevation_bounds(shards, config.patch_size, mean_minimum=limit)

    bands = {int(start): bounds for start, bounds in extrema.items()}
    eligible = [tuple(bounds) for start, bounds in bands.items() if start >= limit]
    band_width = metadata["mean_elevation_band_m"]
    partial_band = math.floor(limit / band_width) * band_width
    if partial_band < limit and partial_band in bands:
        # Whole-band metadata is exact. A cutoff within a band needs the
        # individual patch means, which are available in the retained shards.
        eligible.append(_shard_elevation_bounds(
            shards, config.patch_size, mean_minimum=limit, mean_maximum=partial_band + band_width,
        ))
    return (
        min((low for low, _ in eligible), default=math.inf),
        max((high for _, high in eligible), default=-math.inf),
    )


def measured_elevation_bounds(config: ZnUpscalerConfig) -> ValueRange:
    """Use measured bounds before pairing or adjusting patch contrast."""
    fabdem_min, fabdem_max = _fabdem_elevation_bounds(config)
    etopo_shards = _discover_shards(config.base_dir, MAX_ETOPO_PATCH_Z_LEVEL, config.patch_size)
    etopo_min, etopo_max = _shard_elevation_bounds(
        etopo_shards, config.patch_size, mean_maximum=config.etopo_max_mean_m,
    )
    minimum, maximum = min(fabdem_min, etopo_min), max(fabdem_max, etopo_max)
    if minimum > maximum:
        raise ValueError(f"No measured patches pass the elevation limits for z{config.z_level}")
    return ValueRange(normalize_elevation(minimum), normalize_elevation(maximum))


def _match_remaining_parent(parent, ranked, owners, matches):
    """Find a free candidate, allowing existing assignments to move along the path."""
    parents = deque([parent])
    visited_parents = {parent}
    previous = {}
    while parents:
        parent = parents.popleft()
        for candidate in ranked[parent]:
            if candidate in previous:
                continue
            previous[candidate] = parent
            owner = owners[candidate]
            if owner == -1:
                while candidate != -1:
                    parent = previous[candidate]
                    owners[candidate] = parent
                    candidate, matches[parent] = matches[parent], candidate
                return
            if owner not in visited_parents:
                visited_parents.add(owner)
                parents.append(owner)


def _assign_distinct_patches(distances, candidates, candidate_count):
    # Assign the lowest currently available cost first. A parent losing a
    # conflict proposes its next choice.
    counts = np.isfinite(distances).sum(axis=1)
    ranked = [indices[:count] for indices, count in zip(candidates, counts)]
    matches = np.full(len(ranked), -1, dtype=np.int64)
    owners = np.full(candidate_count, -1, dtype=np.int64)
    proposals = [(distances[parent, 0], parent, 0) for parent in np.flatnonzero(counts)]
    heapify(proposals)
    while proposals:
        _, parent, rank = heappop(proposals)
        candidate = ranked[parent][rank]
        if owners[candidate] == -1:
            owners[candidate] = parent
            matches[parent] = candidate
        else:
            remaining = ranked[parent][rank + 1:]
            free = np.flatnonzero(owners[remaining] < 0)
            if free.size:
                next_rank = rank + 1 + free[0]
                heappush(proposals, (distances[parent, next_rank], parent, next_rank))

    # Keep maximum coverage when a close pair took the sole candidate of
    # another parent. Existing matches are only moved to fill an empty slot.
    for parent in np.flatnonzero((matches < 0) & (counts > 0)):
        _match_remaining_parent(parent, ranked, owners, matches)
    return matches


def _range_scale(parent_range: torch.Tensor, source_range: torch.Tensor) -> torch.Tensor:
    scale = parent_range / torch.where(source_range > 0, source_range, 1.0)
    return torch.where(source_range > 0, scale.clamp_max(1.0), 1.0)


def match_pooled_patches(
    parents: torch.Tensor, candidates: torch.Tensor, mean_tolerance: float, *, scale_ranges: bool = False,
    temperature: float = 0.0,
) -> torch.Tensor:
    """Match distinct candidates by mean-centered pooled distance within the mean tolerance."""
    if not len(parents) or not len(candidates):
        return torch.full((len(parents),), -1, dtype=torch.long, device=parents.device)
    parent_values = parents.flatten(1)
    candidate_values = candidates.flatten(1)
    if temperature:
        # Give candidates with tied distances equal chances to enter the shortlist.
        order = torch.randperm(len(candidates), device=candidates.device)
        candidate_values = candidate_values[order]
    parent_means = parent_values.mean(dim=1, keepdim=True)
    candidate_means = candidate_values.mean(dim=1, keepdim=True)
    mean_gap = parent_means - candidate_means.T
    parent_shape = parent_values - parent_means
    candidate_shape = candidate_values - candidate_means
    # Compute the centered squared distances without allocating the full
    # [parents, candidates, cells] difference tensor.
    cross = parent_shape @ candidate_shape.T
    candidate_energy = candidate_shape.square().sum(dim=1)
    if scale_ranges:
        parent_range = parent_values.amax(dim=1, keepdim=True) - parent_values.amin(dim=1, keepdim=True)
        candidate_range = candidate_values.amax(dim=1) - candidate_values.amin(dim=1)
        scale = _range_scale(parent_range, candidate_range)
        cross.mul_(scale)
        candidate_energy = scale.square_().mul_(candidate_energy)
    distance = cross.mul_(-2).add_(candidate_energy)
    distance.add_(parent_shape.square().sum(dim=1, keepdim=True)).clamp_min_(0)
    distance.masked_fill_(mean_gap.abs() > mean_tolerance, torch.inf)

    # Retain enough candidates for maximum coverage after conflicts are resolved.
    count = max(len(parents), REFERENCE_MATCH_SHORTLIST_SIZE) if temperature else len(parents)
    scores, indices = distance.topk(min(count, len(candidates)), dim=1, largest=False)
    if temperature:
        shortlist_size = min(REFERENCE_MATCH_SHORTLIST_SIZE, scores.shape[1])
        scores.sqrt_().div_(math.sqrt(parent_values.shape[1]))
        shortlist = scores[:, :shortlist_size]
        # Adding log(Exp(1)) noise to the RMSE gives a weighted preference order
        # without replacement, with weights proportional to exp(-RMSE / temperature).
        noise = torch.empty_like(shortlist).exponential_().log_()
        priorities, ranks = (shortlist + temperature * noise).sort(dim=1)
        indices[:, :shortlist_size] = indices[:, :shortlist_size].gather(1, ranks)
        shortlist.copy_(priorities)
        fallback = scores[:, shortlist_size:]
        fallback.copy_(torch.maximum(fallback, priorities[:, -1:]))
        indices = order[indices]
    matches = _assign_distinct_patches(scores.cpu().numpy(), indices.cpu().numpy(), len(candidates))
    return torch.from_numpy(matches).to(parents.device)


def adjust_reference_patches(
    patches: torch.Tensor, pooled: torch.Tensor, queries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align means and cap contrast using paired 5×5 statistics, returning patch scales."""
    dims = (2, 3)
    source_range = pooled.amax(dims, keepdim=True) - pooled.amin(dims, keepdim=True)
    query_range = queries.amax(dims, keepdim=True) - queries.amin(dims, keepdim=True)
    scale = _range_scale(query_range, source_range)
    source_mean = pooled.mean(dims, keepdim=True)
    query_mean = queries.mean(dims, keepdim=True)
    return query_mean + scale * (patches - source_mean), scale.flatten()


class FabdemReferencePatchesStage:
    def __init__(
        self, *, parent_size: int, patches_per_batch: int, tolerance_m: float, fabdem_min_mean_m: float,
        etopo_max_mean_m: float, augment_real_patches: bool = False, match_temperature_m: float = 0.0,
        scale_fabdem_ranges: bool = False,
    ) -> None:
        self.normalization = load_elevation_normalization()
        self.parent_size = parent_size
        self.patches_per_source = patches_per_batch // 2
        self.tolerance_m = tolerance_m
        self.match_temperature = match_temperature_m / self.normalization.std_m
        self.fabdem_min_mean_m = fabdem_min_mean_m
        self.etopo_max_mean_m = etopo_max_mean_m
        self.augment_real_patches = augment_real_patches
        self.scale_fabdem_ranges = scale_fabdem_ranges

    def _means_m(self, patches: torch.Tensor) -> torch.Tensor:
        return patches.mean(dim=(1, 2, 3)) * self.normalization.std_m + self.normalization.mean_m

    @torch.no_grad()
    def run(self, context: TrainingContext[ZnUpscalerStepData]) -> None:
        data = context.step_data
        parents = select_reference_parents(data, self.parent_size)
        parent_means = data.reference_parent_means_m = self._means_m(parents)
        if self.augment_real_patches:
            data.candidate_patches = random_rotate_and_flip(data.candidate_patches)
            data.etopo_candidate_patches = random_rotate_and_flip(data.etopo_candidate_patches)
        data.pooled_fabdem_patches = F.avg_pool2d(data.candidate_patches, 2)
        data.pooled_etopo_patches = F.avg_pool2d(data.etopo_candidate_patches, 2)
        data.fabdem_candidate_means_m = self._means_m(data.pooled_fabdem_patches)
        data.etopo_candidate_means_m = self._means_m(data.pooled_etopo_patches)
        slots, references, data.fabdem_matched, data.etopo_matched, range_scales = self._match(
            data, parents, parent_means, temperature=self.match_temperature,
        )
        with profile_range("references/balance_sources"):
            fabdem = data.fabdem_matched[slots].nonzero(as_tuple=True)[0]
            etopo = data.etopo_matched[slots].nonzero(as_tuple=True)[0]
            count = min(self.patches_per_source, len(fabdem), len(etopo))
            fabdem = fabdem[torch.randperm(len(fabdem), device=slots.device)[:count]]
            etopo = etopo[torch.randperm(len(etopo), device=slots.device)[:count]]
            retained = torch.cat((fabdem, etopo)).sort().values
            slots = data.reference_retained_slots = slots[retained]
            data.real_patches = references[retained]
            data.reference_range_scales = range_scales[retained]
        data.skip_training = slots.numel() == 0
        data.reference_input_patches = parents[slots]
        data.input_map = data.input_map[slots]
        data.input_metric_patches = data.input_metric_patches[slots]
        data.output_metric_rows = data.output_metric_rows[slots]
        data.output_metric_columns = data.output_metric_columns[slots]
        data.output_patch_offsets = tuple(offset[slots] for offset in data.output_patch_offsets)

    @torch.no_grad()
    def interpolation_targets(self, data: ZnUpscalerStepData, generated: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = F.avg_pool2d(generated, 2)
        slots, targets, fabdem_matched, etopo_matched, range_scales = self._match(
            data, pooled, self._means_m(pooled), shift_fabdem=True,
        )
        data.interpolation_reference_range_scales = (
            range_scales[fabdem_matched[slots]], range_scales[etopo_matched[slots]],
        )
        return slots, targets

    def _match(
        self, data: ZnUpscalerStepData, queries: torch.Tensor, query_means: torch.Tensor, *,
        shift_fabdem: bool = False, temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_tolerance = self.tolerance_m / self.normalization.std_m
        pooled_fabdem = data.pooled_fabdem_patches
        pooled_etopo = data.pooled_etopo_patches
        with profile_range("references/match_fabdem"):
            eligible_queries = (query_means >= self.fabdem_min_mean_m).nonzero(as_tuple=True)[0]
            eligible_candidates = (data.fabdem_candidate_means_m >= self.fabdem_min_mean_m).nonzero(as_tuple=True)[0]
            matches = match_pooled_patches(
                queries[eligible_queries], pooled_fabdem[eligible_candidates], mean_tolerance,
                scale_ranges=self.scale_fabdem_ranges, temperature=temperature,
            )
            found = matches >= 0
            fabdem_slots = eligible_queries[found]
            fabdem_indices = eligible_candidates[matches[found]]
            fabdem_references = data.candidate_patches[fabdem_indices]
            if self.scale_fabdem_ranges:
                fabdem_references, fabdem_scales = adjust_reference_patches(
                    fabdem_references, pooled_fabdem[fabdem_indices], queries[fabdem_slots],
                )
            else:
                fabdem_scales = query_means.new_ones((len(fabdem_slots),))
                if shift_fabdem:
                    mean_shift = (queries[fabdem_slots].mean(dim=(2, 3), keepdim=True)
                                  - pooled_fabdem[fabdem_indices].mean(dim=(2, 3), keepdim=True))
                    fabdem_references = fabdem_references + mean_shift
            fabdem_matched = torch.zeros_like(query_means, dtype=torch.bool)
            fabdem_matched[fabdem_slots] = True
        with profile_range("references/match_etopo"):
            eligible_queries = ((query_means <= self.etopo_max_mean_m) & ~fabdem_matched).nonzero(as_tuple=True)[0]
            eligible_candidates = (data.etopo_candidate_means_m <= self.etopo_max_mean_m).nonzero(as_tuple=True)[0]
            matches = match_pooled_patches(
                queries[eligible_queries], pooled_etopo[eligible_candidates], mean_tolerance, scale_ranges=True,
                temperature=temperature,
            )
            found = matches >= 0
            etopo_slots = eligible_queries[found]
            etopo_indices = eligible_candidates[matches[found]]
            etopo_references, etopo_scales = adjust_reference_patches(
                data.etopo_candidate_patches[etopo_indices], pooled_etopo[etopo_indices], queries[etopo_slots],
            )
            etopo_matched = torch.zeros_like(fabdem_matched)
            etopo_matched[etopo_slots] = True

        slots, order = torch.cat((fabdem_slots, etopo_slots)).sort()
        references = torch.cat((fabdem_references, etopo_references))[order]
        range_scales = torch.cat((fabdem_scales, etopo_scales))[order]
        return slots, references, fabdem_matched, etopo_matched, range_scales


class FabdemCoverage:
    """Count empirical support and matched parent roughness during calibration."""

    band_width_m = 50

    def __init__(self, stage: FabdemReferencePatchesStage, device: torch.device):
        self.stage = stage
        self.device = device
        self.radius = math.ceil(12_000 / self.band_width_m)
        size = 2 * self.radius + 1
        self.selected = torch.zeros(size, device=device, dtype=torch.int64)
        self.fabdem_candidates = torch.zeros_like(self.selected)
        self.etopo_candidates = torch.zeros_like(self.selected)
        self.fabdem_matches = torch.zeros_like(self.selected)
        self.etopo_matches = torch.zeros_like(self.selected)
        self.fabdem_retained = torch.zeros_like(self.selected)
        self.etopo_retained = torch.zeros_like(self.selected)
        self.parent_std_sum = torch.zeros(size, device=device)
        self.fabdem_std_sum = torch.zeros_like(self.parent_std_sum)

    def _bins(self, means_m):
        bands = (means_m / self.band_width_m + 0.5).floor().long()
        return (bands + self.radius).clamp(0, 2 * self.radius)

    def update(self, data: ZnUpscalerStepData) -> None:
        parent_bins = self._bins(data.reference_parent_means_m)
        self.selected.scatter_add_(0, parent_bins, torch.ones_like(parent_bins))
        for counts, means_m in ((self.fabdem_candidates, data.fabdem_candidate_means_m),
                                (self.etopo_candidates, data.etopo_candidate_means_m)):
            bins = self._bins(means_m)
            counts.scatter_add_(0, bins, torch.ones_like(bins))
        self.fabdem_matches.scatter_add_(0, parent_bins, data.fabdem_matched.long())
        self.etopo_matches.scatter_add_(0, parent_bins, data.etopo_matched.long())
        if not data.skip_training:
            retained = data.reference_retained_slots
            fabdem = data.fabdem_matched[retained]
            retained_bins = parent_bins[retained]
            self.fabdem_retained.scatter_add_(0, retained_bins, fabdem.long())
            self.etopo_retained.scatter_add_(0, retained_bins, (~fabdem).long())
            bins = retained_bins[fabdem]
            parent_std = data.reference_input_patches[fabdem].std(dim=(1, 2, 3), correction=0)
            fabdem_std = F.avg_pool2d(data.real_patches[fabdem], 2).std(dim=(1, 2, 3), correction=0)
            self.parent_std_sum.scatter_add_(0, bins, parent_std)
            self.fabdem_std_sum.scatter_add_(0, bins, fabdem_std)

    def _uniform_counts(self, maps_dir: Path, level_name: str, seed: int) -> torch.Tensor:
        paths = sorted((maps_dir / level_name).glob("maps_*.npy"))
        if not paths:
            raise FileNotFoundError(f"No materialized map batches found in {maps_dir / level_name}")
        means, _ = _sample_patch_means(
            paths, patch_size=self.stage.parent_size, patches_per_map=1,
            random_generator=np.random.default_rng(seed),
        )
        norm = self.stage.normalization
        bins = self._bins(torch.from_numpy(means).to(self.device) * norm.std_m + norm.mean_m)
        return torch.zeros_like(self.selected).scatter_add_(0, bins, torch.ones_like(bins))

    def save(self, directory: Path, maps_dir: Path, predecessor: str, *, seed: int):
        directory.mkdir(parents=True, exist_ok=True)
        z10 = self._uniform_counts(maps_dir, "z10", seed)
        immediate = z10 if predecessor == "z10" else self._uniform_counts(maps_dir, predecessor, seed)
        width = self.band_width_m
        norm = self.stage.normalization
        centers_m = torch.arange(-self.radius, self.radius + 1) * width
        centers = (centers_m - norm.mean_m) / norm.std_m
        populations = {
            "z10_uniform_parents": z10.cpu(),
            "predecessor_uniform_parents": immediate.cpu(),
            "selected_parents": self.selected.cpu(),
            "fabdem_candidates": self.fabdem_candidates.cpu(),
            "etopo_candidates": self.etopo_candidates.cpu(),
        }
        for name, counts in populations.items():
            density = counts / (counts.sum() * width / norm.std_m)
            save_patch_mean_pdf(torch.stack((centers, density)), directory / f"{name}_patch_mean_pdf.pt")
        selected = populations["selected_parents"]
        matched = self.fabdem_matches.cpu()
        etopo_matched = self.etopo_matches.cpu()
        fabdem_retained = self.fabdem_retained.cpu()
        etopo_retained = self.etopo_retained.cpu()
        unmatched = selected - matched - etopo_matched
        parent_std_m = self.parent_std_sum.cpu() / fabdem_retained.clamp_min(1) * norm.std_m
        fabdem_std_m = self.fabdem_std_sum.cpu() / fabdem_retained.clamp_min(1) * norm.std_m
        document = dict(
            band_width_m=width, band_centers_m=centers_m.tolist(), predecessor=predecessor,
            **{name: counts.tolist() for name, counts in populations.items()},
            tolerance_m=self.stage.tolerance_m, fabdem_min_mean_m=self.stage.fabdem_min_mean_m,
            etopo_max_mean_m=self.stage.etopo_max_mean_m,
            fabdem_matches=matched.tolist(), etopo_matches=etopo_matched.tolist(), unmatched=unmatched.tolist(),
            fabdem_retained=fabdem_retained.tolist(), etopo_retained=etopo_retained.tolist(),
            matched_parent_std_m=parent_std_m.tolist(), matched_fabdem_parent_std_m=fabdem_std_m.tolist(),
        )
        (directory / "coverage.json").write_text(json.dumps(document, indent=2) + "\n")
        self._plot(directory / "coverage.png", centers_m, populations,
                   matched, etopo_matched, unmatched, fabdem_retained, etopo_retained, parent_std_m, fabdem_std_m)
        print(f"Calibration reference coverage: {matched.sum().item():,} FABDEM, "
              f"{etopo_matched.sum().item():,} ETOPO, {unmatched.sum().item():,} unmatched. "
              f"Retained {fabdem_retained.sum().item():,} FABDEM and {etopo_retained.sum().item():,} ETOPO. "
              f"Saved coverage to {directory}")

    @staticmethod
    def _plot(path, centers, populations, matched, etopo_matched, unmatched,
              fabdem_retained, etopo_retained, parent_std, fabdem_std):
        plt = _pyplot()
        figure, (density_axis, match_axis, std_axis) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for name, counts in populations.items():
            if name == "predecessor_uniform_parents" and torch.equal(counts, populations["z10_uniform_parents"]):
                continue
            density_axis.plot(centers, counts / counts.sum(), label=name.replace("_", " "))
        density_axis.set_ylabel("Fraction per band")
        density_axis.legend()
        selected = populations["selected_parents"]
        populated = selected > 0
        for name, counts in (("FABDEM matched", matched), ("ETOPO matched", etopo_matched), ("Unmatched", unmatched),
                             ("FABDEM retained", fabdem_retained), ("ETOPO retained", etopo_retained)):
            match_axis.scatter(centers[populated], counts[populated] / selected[populated], label=name, s=8)
        match_axis.set_ylabel("Fraction of selected parents")
        match_axis.legend()
        retained = fabdem_retained > 0
        std_axis.plot(centers[retained], parent_std[retained], label="Generated parents")
        std_axis.plot(centers[retained], fabdem_std[retained], label="FABDEM parents")
        std_axis.set_ylabel("Mean patch standard deviation (m)")
        std_axis.set_xlabel("Patch mean elevation (m)")
        std_axis.legend()
        figure.tight_layout()
        figure.savefig(path, dpi=150)
        plt.close(figure)
