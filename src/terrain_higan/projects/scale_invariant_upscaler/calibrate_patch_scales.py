"""Fit map-critic-style asinh divisors from mean-balanced physical patches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.etopo.sampling import sample_patches, balanced_indices
from terrain_higan.etopo.normalization import fit_asinh_divisor
from terrain_higan.paths import DEFAULT_RUNS_DIR


@torch.inference_mode()
def measure_patch_scales(base_dir, *, candidates=2_000_000, selected=125_000, seed=42):
    normalization = load_elevation_normalization()
    rows = []
    for z in (7, 8, 9, 10):
        rng = np.random.default_rng(seed + z)
        patches = sample_patches(Path(base_dir), z, candidates, rng)
        patches = patches[np.ptp(patches, axis=(-2, -1)) > 0]
        indices = balanced_indices(patches.mean((-2, -1), dtype=np.float64), selected, 100, rng)
        target = torch.from_numpy(patches[indices]).double().unsqueeze(1) / normalization.std_m
        parents = F.avg_pool2d(target, 2)
        centered = parents - parents.mean((-2, -1), keepdim=True)
        scale = 1 / fit_asinh_divisor(centered)
        residuals = target - F.interpolate(parents, scale_factor=2, mode="nearest")
        residual_scale = fit_asinh_divisor(residuals * scale)
        rows.append(dict(z=z, count=len(indices), input_scale=scale, residual_output_scale=residual_scale,
                         input_asinh_std=torch.asinh(centered * scale).std(correction=0).item(),
                         residual_asinh_std=torch.asinh(residuals * scale / residual_scale).std(correction=0).item()))
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_ETOPO_BASE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS_DIR / "scale_invariant_upscaler/patch_scales.json")
    args = parser.parse_args()
    rows = measure_patch_scales(args.base_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
