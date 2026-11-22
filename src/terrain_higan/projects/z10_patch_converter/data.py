"""Shared std-filtered, mean-balanced calibration/training patch selection."""
from dataclasses import dataclass
from pathlib import Path

import torch

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR, ETOPOShardIterableDataset
from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.paths import DEFAULT_DATA_DIR
from terrain_higan.training.real_patches import random_rotate_and_flip


MIN_PATCH_STD = 1e-12
SAMPLING_POLICY = "capped_inverse_pdf_std_ge_1e-12_square_symmetries"


@torch.no_grad()
def select_patches(candidates, pdf, count, *, central_fraction=0.95, cap_stddevs=5.0,
                   augment=True):
    """Shared calibration/training selection in global normalized units."""
    candidates = candidates[candidates.std(dim=(1, 2, 3), correction=0) >= MIN_PATCH_STD]
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} candidates with std >= 1e-12 for {count} selected patches")
    indices = select_pdf_weighted_patches(candidates, pdf, sample_count=count,
                                           central_fraction=central_fraction, cap_stddevs=cap_stddevs)
    selected = candidates[indices]
    return random_rotate_and_flip(selected) if augment else selected


class SelectPatchesStage:
    def __init__(self, pdf, count, *, central_fraction=0.95, cap_stddevs=5.0):
        self.pdf, self.count = pdf, count
        self.central_fraction, self.cap_stddevs = central_fraction, cap_stddevs

    def run(self, context):
        context.step_data.real_patches = select_patches(
            context.step_data.candidate_patches, self.pdf, self.count,
            central_fraction=self.central_fraction, cap_stddevs=self.cap_stddevs)


@dataclass
class RealPatchBatch:
    z9: torch.Tensor
    z10: torch.Tensor


class RealPatchLoader:
    """Stream equal-size batches in shared z0-normalized elevation units.

    Balancing uses each level's saved patch-mean PDF and capped inverse-density
    weights, matching existing trainers. Rows across levels are not spatial pairs.
    Reading and selection run on CPU; the eventual trainer owns CUDA transfer.
    """

    def __init__(self, *, patches_per_batch: int = 1024,
                 candidates_per_level: int = 16384,
                 base_dir: Path = DEFAULT_ETOPO_BASE_DIR,
                 analysis_dir: Path = DEFAULT_DATA_DIR / "stats",
                 central_fraction: float = 0.95, cap_stddevs: float = 5.0,
                 augment: bool = True):
        if not 0 < patches_per_batch <= candidates_per_level:
            raise ValueError("Need 0 < patches_per_batch <= candidates_per_level")
        self.patches_per_batch = patches_per_batch
        self.central_fraction = central_fraction
        self.cap_stddevs = cap_stddevs
        self.augment = augment
        self.datasets = {
            z: ETOPOShardIterableDataset(base_dir, z, 10, candidates_per_level)
            for z in (9, 10)
        }
        self.pdfs = {
            z: torch.load(analysis_dir / f"z{z}" / "patch_mean_pdf.pt",
                          weights_only=True, map_location="cpu")
            for z in (9, 10)
        }

    def __iter__(self):
        streams = {z: iter(dataset) for z, dataset in self.datasets.items()}
        while True:
            selected = {}
            for z, stream in streams.items():
                candidates = next(stream).reshape(-1, 1, 10, 10)
                selected[z] = select_patches(
                    candidates, self.pdfs[z], self.patches_per_batch,
                    central_fraction=self.central_fraction, cap_stddevs=self.cap_stddevs,
                    augment=self.augment,
                )
            yield RealPatchBatch(z9=selected[9], z10=selected[10])
