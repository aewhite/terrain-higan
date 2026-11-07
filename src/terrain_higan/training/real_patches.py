"""Select elevation-balanced real terrain targets from loaded ETOPO candidates."""


import torch

from terrain_higan.constants import SYNTHETIC_SOURCE_Z_LEVEL, SYNTHETIC_STD_SCALES
from terrain_higan.etopo.normalization import scale_patch_deviations
from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.training.training_loop import TrainingContext


def random_rotate_and_flip(patches: torch.Tensor) -> torch.Tensor:
    """Choose independently among the eight square symmetries for each patch."""
    transforms = torch.randint(8, (len(patches), 1, 1, 1), device=patches.device)
    # Transposition plus row/column flips cover all quarter-turn rotations and
    # reflections, with each orientation equally likely and no interpolation.
    patches = torch.where((transforms & 1) != 0, patches.transpose(-2, -1), patches)
    patches = torch.where((transforms & 2) != 0, patches.flip(-2), patches)
    return torch.where((transforms & 4) != 0, patches.flip(-1), patches)


class SelectRealPatchesStage:
    def __init__(
        self, *, z_level: int, patch_mean_pdf: torch.Tensor, patches_per_batch: int,
        central_fraction: float = 0.95, cap_stddevs: float = 5.0,
    ) -> None:
        self._z_level = z_level
        self._pdf = patch_mean_pdf
        self._count = patches_per_batch
        self._central_fraction, self._cap_stddevs = central_fraction, cap_stddevs

    @torch.no_grad()
    def run(self, context: TrainingContext) -> None:
        candidates = context.step_data.candidate_patches
        if self._z_level > SYNTHETIC_SOURCE_Z_LEVEL:
            candidates = scale_patch_deviations(
                candidates, SYNTHETIC_STD_SCALES[self._z_level - SYNTHETIC_SOURCE_Z_LEVEL - 1],
            )
        indices = select_pdf_weighted_patches(
            candidates, self._pdf, sample_count=self._count,
            central_fraction=self._central_fraction, cap_stddevs=self._cap_stddevs,
        )
        context.step_data.real_patches = random_rotate_and_flip(candidates[indices])
