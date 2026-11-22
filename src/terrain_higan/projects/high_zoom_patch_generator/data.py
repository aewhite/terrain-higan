"""Predecessor-map crop selection and calibration in shared z0 elevation units."""
import json
from pathlib import Path

import torch

from terrain_higan.etopo.analyze_patches import fit_patch_mean_pdf
from terrain_higan.etopo.normalization import fit_asinh_divisor
from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.training.map_batches import MapBatchSource
from terrain_higan.training.real_patches import random_crops, random_rotate_and_flip


def source_provenance(config, normalization):
    directory = config.source_dir.resolve()
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if metadata is not None:
        if metadata["z_level"] != config.z_level - 1:
            raise ValueError("Predecessor metadata has the wrong z_level")
        if metadata["elevation_normalization"] != normalization:
            raise ValueError("Predecessor elevation normalization differs from z0")
    files = [dict(name=path.name, bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
             for path in sorted(directory.glob("maps_*.npy"))]
    if not files:
        raise FileNotFoundError(f"No predecessor maps in {directory}")
    return dict(directory=str(directory), metadata=metadata, files=files,
                units="z0_normalized_elevation", legacy_units_assumed=metadata is None)


def load_candidates(source, count, device, *, generator=None):
    maps = torch.from_numpy(source.take(count)).to(device=device, dtype=torch.float32)
    crops, _, _ = random_crops(maps, 5, generator=generator)
    return crops


@torch.no_grad()
def calibrate_predecessor(config, normalization, device):
    provenance = source_provenance(config, normalization)
    source = MapBatchSource(config.source_dir, map_size=config.source_map_size)
    rng = torch.Generator(device=device).manual_seed(config.seed + 1)
    batches = []
    for start in range(0, config.calibration_samples, config.candidates_per_batch):
        batches.append(load_candidates(source, min(config.candidates_per_batch, config.calibration_samples - start),
                                       device, generator=rng))
    patches = torch.cat(batches).double()
    if len(patches) < 2:
        raise ValueError("Calibration requires at least two predecessor crops")
    means = patches.mean((1, 2, 3))
    divisor = fit_asinh_divisor(patches - means[:, None, None, None])
    pdf = fit_patch_mean_pdf(means).float().cpu()
    return dict(divisor=divisor, mean_pdf=pdf, sample_count=len(patches), seed=config.seed + 1,
                predecessor=provenance, elevation_normalization=normalization)


class PredecessorStage:
    def __init__(self, config, mean_pdf, device):
        self.config, self.pdf, self.device = config, mean_pdf.to(device), device
        self.source = MapBatchSource(config.source_dir, map_size=config.source_map_size)

    @torch.no_grad()
    def run(self, context):
        candidates = load_candidates(self.source, self.config.candidates_per_batch, self.device)
        indices = select_pdf_weighted_patches(
            candidates, self.pdf, sample_count=self.config.patches_per_batch,
            central_fraction=self.config.central_fraction, cap_stddevs=self.config.cap_stddevs,
        )
        data = context.step_data
        data.real_coarse = random_rotate_and_flip(candidates[indices])
        data.mean_context = data.real_coarse.mean((2, 3))
