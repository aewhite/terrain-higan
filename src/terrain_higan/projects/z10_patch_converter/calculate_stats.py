"""Fit z9/z10 asinh scales and non-DC DCT log-mean trends for the converter.

Run: python -m terrain_higan.projects.z10_patch_converter.calculate_stats
Use the same std >= 1e-12, inverse-PDF balanced selection and augmentation as training.
Raw meters receive shared z0 normalization and per-patch mean subtraction.
Asinh and DCT measurements both use these deviations before spectral scaling;
the DCT is computed on per-patch standardized deviations before asinh compression,
then log(std) is restored before batch averaging. Only z9 and z10 enter the fits.
Smooth-loss targets are calibrated on z10 references using per-cell relative
epsilon, then shifted by the original z9/z10 mean-log slope.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.etopo.dct_scaling import dct_basis
from terrain_higan.etopo.normalization import fit_asinh_divisor, normalize_elevation
from terrain_higan.etopo.sampling import sample_patches
from terrain_higan.paths import DEFAULT_DATA_DIR
from terrain_higan.projects.z10_patch_converter.data import MIN_PATCH_STD, SAMPLING_POLICY, select_patches
from terrain_higan.projects.z10_patch_converter.spectral import (
    MAGNITUDE_FLOOR, RELATIVE_SMOOTHING, patch_dct_log_magnitudes,
    patch_dct_smooth_log_magnitudes,
)


DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "stats" / "z10_patch_converter" / "stats.json"


def measure_patches(patches: np.ndarray) -> dict:
    """Measure globally normalized (B, 10, 10) patches in float64."""
    values = torch.from_numpy(patches.astype(np.float64))[:, None]
    values = values[values.std(dim=(1, 2, 3), correction=0) >= MIN_PATCH_STD]
    if not len(values):
        raise ValueError("No patches with std >= 1e-12 for calibration")
    tensor = values - values.mean(dim=(-2, -1), keepdim=True)
    with torch.inference_mode():
        scale = 1.0 / fit_asinh_divisor(tensor)
        achieved_std = torch.asinh(tensor * scale).std(correction=0).item()
    logs = patch_dct_log_magnitudes(values, torch.from_numpy(dct_basis()))
    log_mean = logs.mean(dim=0)
    epsilon = RELATIVE_SMOOTHING * log_mean.exp()
    smooth_logs = patch_dct_smooth_log_magnitudes(values, torch.from_numpy(dct_basis()), epsilon)
    return {
        "patch_count": len(values),
        "asinh_scale": scale,
        "asinh_std": achieved_std,
        "dct_log_mean": log_mean.tolist(),
        "dct_smooth_log_mean": smooth_logs.mean(dim=0).tolist(),
    }


def fit_zoom_functions(levels: dict[int, dict]) -> dict:
    """Exact two-point lines: value(z) = value_at_z10 + (z - 10) * slope."""
    mean9 = np.asarray(levels[9]["dct_log_mean"])
    mean10 = np.asarray(levels[10]["dct_log_mean"])
    return {
        "format_version": 4,
        "minimum_patch_std": MIN_PATCH_STD,
        "fit_zoom_levels": [9, 10],
        "reference_zoom": 10,
        "input_space": "shared_z0_normalized_per_patch_mean_centered",
        "asinh_scale": {
            "value_at_z10": levels[10]["asinh_scale"],
            "slope_per_zoom": levels[10]["asinh_scale"] - levels[9]["asinh_scale"],
            "fit_space": "s",
            "population_std_target": 1.0,
        },
        "dct_log_mean": {
            "value_at_z10": mean10.tolist(),
            "slope_per_zoom": (mean10 - mean9).tolist(),
            "cells": [[row, col] for row in range(10) for col in range(10) if (row, col) != (0, 0)],
            "magnitude_floor": MAGNITUDE_FLOOR,
            "transform": "orthonormal_dct_ii",
            "measurement": "per_patch_std_normalized_dct_plus_log_std",
            "input_space": "before_asinh_and_spectral_normalization",
        },
        "dct_smoothing": {
            "relative_epsilon": RELATIVE_SMOOTHING,
            "reference_smooth_log_mean": levels[10]["dct_smooth_log_mean"],
            "target_method": "z10_reference_shifted_by_original_z9_z10_log_slope",
        },
        "measured_levels": {str(z): levels[z] for z in (9, 10)},
    }


def predict_asinh_scale(stats: dict, zoom: int) -> float:
    """Return s for asinh(x*s), extrapolating s itself rather than ln(s)."""
    fit = stats["asinh_scale"]
    scale = fit["value_at_z10"] + (zoom - stats["reference_zoom"]) * fit["slope_per_zoom"]
    if scale <= 0:
        raise ValueError(f"Linear asinh scale is nonpositive at z{zoom}: {scale}")
    return scale


def predict_dct_log_mean(stats: dict, zoom: int) -> np.ndarray:
    """Return 99 expected mean log magnitudes, in saved row-major cell order."""
    fit = stats["dct_log_mean"]
    return (np.asarray(fit["value_at_z10"])
            + (zoom - stats["reference_zoom"]) * np.asarray(fit["slope_per_zoom"]))


def predict_dct_smoothing_epsilon(stats: dict, zoom: int) -> np.ndarray:
    return stats["dct_smoothing"]["relative_epsilon"] * np.exp(predict_dct_log_mean(stats, zoom))


def predict_dct_smooth_log_mean(stats: dict, zoom: int) -> np.ndarray:
    """Measure the same smooth statistic on spectrally shifted z10 references.

    If each z10 coefficient and epsilon are multiplied by the same per-cell
    gain, log(hypot(c, epsilon)) shifts by log(gain) exactly. Thus the original
    z9/z10 DCT slope is retained without treating unsmoothed means as targets
    for a different statistic. The asinh scale prediction is unchanged.
    """
    reference = np.asarray(stats["dct_smoothing"]["reference_smooth_log_mean"])
    return reference + (zoom - stats["reference_zoom"]) * np.asarray(stats["dct_log_mean"]["slope_per_zoom"])


def calculate_stats(*, base_dir: Path = DEFAULT_ETOPO_BASE_DIR,
                    candidates_per_level: int = 2_000_000,
                    selected_per_level: int = 125_000,
                    analysis_dir: Path = DEFAULT_DATA_DIR / "stats",
                    central_fraction: float = 0.95, cap_stddevs: float = 5.0,
                    seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    levels = {}
    pdfs = {}
    for zoom in (9, 10):
        patches = sample_patches(base_dir, zoom, candidates_per_level, rng)
        candidates = torch.from_numpy(normalize_elevation(patches)).reshape(-1, 1, 10, 10)
        pdf = torch.load(analysis_dir / f"z{zoom}" / "patch_mean_pdf.pt",
                         weights_only=True, map_location="cpu")
        pdfs[str(zoom)] = pdf.tolist()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + zoom)
            selected = select_patches(candidates, pdf, selected_per_level,
                                       central_fraction=central_fraction, cap_stddevs=cap_stddevs)
        levels[zoom] = measure_patches(selected[:, 0].numpy())
        print(f"z{zoom}: {selected_per_level:,} selected; s={levels[zoom]['asinh_scale']:.9g}; "
              f"achieved std={levels[zoom]['asinh_std']:.9g}", flush=True)
    stats = fit_zoom_functions(levels)
    stats["elevation_normalization"] = asdict(load_elevation_normalization())
    stats["patch_mean_pdfs"] = pdfs
    stats["sampling"] = {
        "base_dir": str(base_dir), "candidates_per_level": candidates_per_level,
        "selected_per_level": selected_per_level, "central_fraction": central_fraction,
        "cap_stddevs": cap_stddevs, "analysis_dir": str(analysis_dir),
        "seed": seed, "policy": SAMPLING_POLICY,
    }
    return stats


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_ETOPO_BASE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--candidates-per-level", type=int, default=2_000_000)
    parser.add_argument("--selected-per-level", type=int, default=125_000)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_DATA_DIR / "stats")
    parser.add_argument("--central-fraction", type=float, default=0.95)
    parser.add_argument("--cap-stddevs", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.candidates_per_level, args.selected_per_level) <= 0:
        parser.error("Patch counts must be positive")
    if not 0 < args.central_fraction <= 1 or args.cap_stddevs < 0:
        parser.error("Invalid inverse-PDF weight settings")
    if args.selected_per_level > args.candidates_per_level:
        parser.error("--selected-per-level must not exceed --candidates-per-level")
    stats = calculate_stats(base_dir=args.base_dir, candidates_per_level=args.candidates_per_level,
                            selected_per_level=args.selected_per_level,
                            analysis_dir=args.analysis_dir, central_fraction=args.central_fraction,
                            cap_stddevs=args.cap_stddevs, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
