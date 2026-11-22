"""Mean-balanced real z10 targets and their exactly paired parents."""
import torch
from torch.nn import functional as F

from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.models import prepare_parent
from terrain_higan.training.real_patches import random_rotate_and_flip


SAMPLING_POLICY = "z10_capped_inverse_pdf_nonflat_targets_and_parents_square_symmetries"


def nonflat_mask(patches, parent_std):
    return ((patches.std((1, 2, 3), correction=0) > 0)
            & (parent_std.flatten() > 0))


class SelectPatchesStage:
    def __init__(self, config, pdf):
        self.config, self.pdf = config, pdf

    @torch.no_grad()
    def run(self, context):
        data = context.step_data
        candidates = random_rotate_and_flip(data.candidate_patches)
        parents = F.avg_pool2d(candidates, 2)
        parent_std, parent_mean = patch_std_mean(parents)
        valid = nonflat_mask(candidates, parent_std).nonzero(as_tuple=True)[0]
        candidates = candidates[valid]
        if len(candidates) < self.config.patches_per_batch:
            raise ValueError(f"Only {len(candidates)} nonflat z10 targets with nonflat parents for "
                             f"{self.config.patches_per_batch} selected patches; increase candidates_per_batch")
        indices = select_pdf_weighted_patches(
            candidates, self.pdf, sample_count=self.config.patches_per_batch,
            central_fraction=self.config.central_fraction, cap_stddevs=self.config.cap_stddevs,
        )
        data.real_patches = candidates[indices]
        selected = valid[indices]
        data.parent_inputs = prepare_parent(parents[selected], parent_std[selected], parent_mean[selected])
