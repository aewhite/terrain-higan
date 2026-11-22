"""Crop, augment, and select terrain training targets."""


import torch

from terrain_higan.etopo.dct_scaling import real_targets, synthetic_transform
from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.training.training_loop import TrainingContext


def extract_crops(maps, rows, columns, size):
    offsets = torch.arange(size, device=maps.device)
    indices = torch.arange(len(maps), device=maps.device)
    return maps[indices[:, None, None], 0,
                rows[:, None, None] + offsets[None, :, None],
                columns[:, None, None] + offsets[None, None, :]][:, None]


def random_crops(maps, size, *, generator=None):
    """Draw one uniformly positioned square crop per single-channel map."""
    rows = torch.randint(maps.shape[-2] - size + 1, (len(maps),), device=maps.device, generator=generator)
    columns = torch.randint(maps.shape[-1] - size + 1, (len(maps),), device=maps.device, generator=generator)
    return extract_crops(maps, rows, columns, size), rows, columns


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
        if z_level > 10:
            synthetic_transform(z_level)
        self._pdf = patch_mean_pdf
        self._count = patches_per_batch
        self._central_fraction, self._cap_stddevs = central_fraction, cap_stddevs

    @torch.no_grad()
    def run(self, context: TrainingContext) -> None:
        candidates = real_targets(context.step_data.candidate_patches, self._z_level)
        indices = select_pdf_weighted_patches(
            candidates, self._pdf, sample_count=self._count,
            central_fraction=self._central_fraction, cap_stddevs=self._cap_stddevs,
        )
        context.step_data.real_patches = random_rotate_and_flip(candidates[indices])
