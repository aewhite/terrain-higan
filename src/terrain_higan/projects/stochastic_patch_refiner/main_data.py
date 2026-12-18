"""PDF-balanced generated parents and routing for the main refiners."""

from concurrent.futures import ThreadPoolExecutor

import torch

from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.models import expand_parent, frozen_refinement, prepare_parent
from terrain_higan.training.map_batches import MapBatchSource
from terrain_higan.training.patch_calibration import fit_asinh
from terrain_higan.training.real_patches import random_crops, random_rotate_and_flip


LOW_ELEVATION_M = -500.0
HIGH_ELEVATION_M = 100.0


@torch.no_grad()
def route_parents(patches, router, normalization):
    means = patches.mean(dim=(1, 2, 3))
    thresholds = (means.new_tensor((LOW_ELEVATION_M, HIGH_ELEVATION_M)) - normalization["mean_m"]) / normalization["std_m"]
    below = means <= thresholds[0]
    above = means >= thresholds[1]
    transition = ~(below | above)
    weight = above.to(means)
    if transition.any():
        weight[transition] = (2 * router(patches[transition])).clamp(0, 1)
    return weight, below, above


def si_residual(targets, parents, std):
    return (targets - expand_parent(parents)) / torch.where(std > 0, std, 1)


class MapParents:
    def __init__(self, config, device, *, seed):
        self.config = config
        self.device = device
        self.maps = MapBatchSource(config.maps_dir / config.predecessor_name, map_size=config.input_map_size)
        self.rng = torch.Generator().manual_seed(seed)

    def read(self):
        maps = torch.from_numpy(self.maps.take(self.config.candidates_per_batch))
        crops, _, _ = random_crops(maps, self.config.patch_size // 2, generator=self.rng)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                return crops.pin_memory()
        return crops

    def select(self, candidates, pdf, count):
        candidates = candidates.to(self.device, non_blocking=True)
        indices = select_pdf_weighted_patches(
            candidates, pdf, sample_count=count, central_fraction=self.config.central_fraction,
            cap_stddevs=self.config.cap_stddevs,
        )
        parents = candidates[indices]
        return random_rotate_and_flip(parents) if self.config.augment_real_patches else parents


class MainParentsStage:
    def __init__(self, source, pdf, router, normalization):
        self.source, self.pdf = source, pdf
        self.router, self.normalization = router, normalization
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="refiner-maps")
        self.pending = self.executor.submit(source.read)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

    @torch.no_grad()
    def run(self, context):
        candidates = self.pending.result()
        if context.step_number < self.source.config.num_steps:
            self.pending = self.executor.submit(self.source.read)
        patches = self.source.select(candidates, self.pdf, self.source.config.patches_per_batch)
        data = context.step_data
        data.parent = prepare_parent(patches, *patch_std_mean(patches))
        data.fabdem_weight, data.below, data.above = route_parents(patches, self.router, self.normalization)


@torch.no_grad()
def fit_main_residual(config, source, pdf, teachers, router, normalization):
    """Fit the student's transform from the routed mixture of teacher residuals."""
    remaining = config.calibration_sample_size
    residuals = []
    while remaining:
        count = min(remaining, config.patches_per_batch)
        parents = source.select(source.read(), pdf, count)
        std, _ = patch_std_mean(parents)
        weights, _, _ = route_parents(parents, router, normalization)
        fabdem = torch.rand_like(weights) < weights
        for teacher, mask in ((teachers["predecessor"], ~fabdem), (teachers["fabdem"], fabdem)):
            if mask.any():
                subset = parents[mask]
                target = frozen_refinement(teacher, subset)
                residuals.append(si_residual(target, subset, std[mask]))
        remaining -= count
    fit = fit_asinh(residuals)
    if fit is None:
        raise ValueError("Cannot fit the main refiner from teacher outputs without residual variation")
    return fit
