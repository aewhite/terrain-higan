"""Mean-balanced real targets and their exactly paired parents."""
import torch
from torch.nn import functional as F

from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.models import prepare_parent
from terrain_higan.training.patch_calibration import add_patch_noise
from terrain_higan.training.real_patches import random_rotate_and_flip


SAMPLING_POLICY = "capped_inverse_pdf_all_targets_with_pixel_noise_with_configurable_square_symmetries"


class SelectPatchesStage:
    def __init__(self, config, pdf, *, noise_std):
        self.config, self.pdf = config, pdf
        self.noise_std = noise_std

    @torch.no_grad()
    def run(self, context):
        data = context.step_data
        candidates = add_patch_noise(data.candidate_patches, stddev=self.noise_std)
        if self.config.augment_real_patches:
            candidates = random_rotate_and_flip(candidates)
        indices = select_pdf_weighted_patches(
            candidates, self.pdf, sample_count=self.config.patches_per_batch,
            central_fraction=self.config.central_fraction, cap_stddevs=self.config.cap_stddevs,
        )
        data.real_patches = candidates[indices]
        parents = F.avg_pool2d(data.real_patches, 2)
        data.parent_inputs = prepare_parent(parents, *patch_std_mean(parents))
