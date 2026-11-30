"""Elevation-balanced z7–z10 raw-patch or nearest-upscaling residual diagnostics.

Run: python -m terrain_higan.research.plot_dct_histograms --source raw
Use --source residual for patch-standardized nearest-upscaling residuals.
Both modes randomly sample candidates without replacement, discard flat patches,
then balance selection across occupied equal-width patch-mean elevation bins.
Raw patches use shared z0 elevation normalization and have their individual
means subtracted before spectral scaling. Residuals retain the existing per-patch population-std
normalization, followed by subtraction of nearest(avg_pool(patch)).

The common pipeline computes one pooled mean log DCT magnitude per zoom,
across the 99 non-DC cells, with a 1e-12 magnitude floor. Each zero-mean input is multiplied
by exp(-mean), then DCTs and statistics are recomputed. The floor means the
achieved mean may differ from zero, especially for exact-zero coefficients.
Both the original and achieved means are recorded in the scales CSV.

Each mode produces pixel log-magnitude histograms, non-DC DCT histograms,
non-DC mean DCT curves, pixel log scales and log stds, before-scaling std curves,
and linear/log spectral multiplier curves. DC occupies the legend cell in the
DCT grids; CSVs retain its statistics. Exact-zero pixels are omitted from pixel
log statistics and counted separately. Raw mode requires shared z0 calibration.

Each non-DC original log mean is fitted through z9 and z10. Subtracting the
pooled log mean defines its normalized component without reapplying the floor;
adding the pooled trend back gives
log_mean(z) = log_at_10 + (z - 10) * log_slope. Fits, z11–z20 predictions,
and log/magnitude prediction grids are saved with the diagnostics. The default
raw prediction CSV goes under the data directory's analysis subdirectory.
Exponentiating predicts geometric-mean magnitude, not mean absolute magnitude.
Before spectral scaling, fit one asinh multiplier s per zoom so that the pooled
population std of asinh(x*s) is one. Save s, ln(s), the reciprocal divisor, and
achieved std in *_asinh_scales.csv; *_asinh_scales.png plots s and ln(s).
These fits are diagnostics and do not change the inputs to the DCT charts.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from torch.nn import functional as F

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.etopo.dct_scaling import MAGNITUDE_FLOOR, dct_coefficients
from terrain_higan.etopo.normalization import fit_asinh_divisor, normalize_elevation
from terrain_higan.models.upscaling import upscale_input_map_2x
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_RUNS_DIR


def sample_patches(base_dir: Path, zoom: int, count: int,
                   rng: np.random.Generator) -> np.ndarray:
    shards = sorted((base_dir / f"z{zoom}" / "10x10").glob("shard-*"))
    sizes = []
    for shard in shards:
        size = shard.stat().st_size
        if size % 400:
            raise ValueError(f"Incomplete float32 10x10 patch in {shard}")
        sizes.append(size // 400)
    total = sum(sizes)
    if total < count:
        raise ValueError(f"z{zoom}: requested {count:,} candidates but only {total:,} available")
    indices = np.sort(rng.choice(total, count, replace=False))
    patches = np.empty((count, 10, 10), dtype=np.float32)
    offset = 0
    for shard, size in zip(shards, sizes):
        first, last = np.searchsorted(indices, [offset, offset + size])
        if last > first:
            source = np.memmap(shard, dtype=np.float32, mode="r", shape=(size, 10, 10))
            patches[first:last] = source[indices[first:last] - offset]
        offset += size
    return patches


def balanced_indices(means: np.ndarray, count: int, bins: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Equal quotas over occupied equal-width bins, limited by available samples."""
    if len(means) < count:
        raise ValueError(f"Need {count:,} nonflat patches; found {len(means):,}")
    _, edges = np.histogram(means, bins=bins)
    labels = np.searchsorted(edges[1:-1], means, side="right")
    capacities = np.bincount(labels, minlength=bins)
    quotas = np.zeros(bins, dtype=int)
    remaining = count
    while remaining:
        active = np.flatnonzero(quotas < capacities)
        # Randomize who gets a remainder when count is not divisible by bins.
        rng.shuffle(active)
        increment = max(1, remaining // len(active))
        for index in active:
            take = min(increment, capacities[index] - quotas[index], remaining)
            quotas[index] += take
            remaining -= take
    order = np.argsort(labels, kind="stable")
    boundaries = np.concatenate(([0], np.cumsum(capacities)))
    return np.concatenate([
        rng.choice(order[boundaries[i]:boundaries[i + 1]], quota, replace=False)
        for i, quota in enumerate(quotas) if quota
    ])


RAW_DCT_PREDICTIONS_PATH = DEFAULT_DATA_DIR / "analysis" / "raw_dct_predictions.csv"
ZOOMS = (7, 8, 9, 10)
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red")


def normalized_residuals(patches: np.ndarray) -> np.ndarray:
    """base = nearest(avg_pool(base)) + residual; correction=0 std."""
    tensor = torch.from_numpy(patches).to(torch.float64).unsqueeze(1)
    mean = tensor.mean(dim=(-2, -1), keepdim=True)
    std = tensor.std(dim=(-2, -1), correction=0, keepdim=True)
    if (std == 0).any():
        raise ValueError("Flat patches must be removed before normalization")
    base = (tensor - mean) / std
    coarse = F.avg_pool2d(base, 2)
    baseline = upscale_input_map_2x(coarse, mode="nearest")
    return (base - baseline).squeeze(1).numpy()


def load_patches(base_dir: Path, zoom: int, candidates: int, selected: int,
                   elevation_bins: int, rng: np.random.Generator) -> np.ndarray:
    patches = sample_patches(base_dir, zoom, candidates, rng)
    nonflat = np.ptp(patches, axis=(-2, -1)) > 0
    patches = patches[nonflat]
    means = patches.mean(axis=(-2, -1), dtype=np.float64)
    indices = balanced_indices(means, selected, elevation_bins, rng)
    chosen_means = means[indices]
    print(f"z{zoom}: sampled {candidates:,}; removed {candidates - len(patches):,} flat; "
          f"selected {len(indices):,}; mean elevation range "
          f"{chosen_means.min():.2f} to {chosen_means.max():.2f} m", flush=True)
    return patches[indices]


def prepare_patches(patches: np.ndarray, source: str) -> np.ndarray:
    """Choose the input field before applying the shared per-zoom DCT scale."""
    if source == "residual":
        return normalized_residuals(patches)
    if source == "raw":
        values = normalize_elevation(patches.astype(np.float64))
        return values - values.mean(axis=(-2, -1), keepdims=True)
    raise ValueError(f"Unknown source: {source}")


def draw_histograms(ax, values: dict[int, np.ndarray], bins: int, *, compact=False):
    low = min(float(x.min()) for x in values.values())
    high = max(float(x.max()) for x in values.values())
    if low == high:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, bins + 1)
    for line, (zoom, color) in enumerate(zip(ZOOMS, COLORS)):
        sample = values[zoom].ravel()
        ax.hist(sample, bins=edges, density=True, histtype="step", color=color,
                linewidth=1.1, label=f"z{zoom}")
        label = (f"z{zoom} min {sample.min():.3g} / max {sample.max():.3g} / "
                 f"mean {sample.mean():.3g}")
        ax.text(0.02, 0.98 - line * (0.115 if compact else 0.065), label,
                transform=ax.transAxes, va="top", color=color,
                fontsize=6 if compact else 9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.2))
    ax.set_xlim(low, high)


def pixel_log_magnitudes(values: np.ndarray) -> np.ndarray:
    """Exact zeros have no finite log magnitude; retain every nonzero value."""
    return np.log(np.abs(values[values != 0]))


def dct_log_magnitudes(values: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(np.abs(dct_coefficients(values)), MAGNITUDE_FLOOR))


def normalize_dct(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Apply one scalar from the pooled log-DCT mean, excluding DC."""
    mean = float(dct_log_magnitudes(values).reshape(len(values), -1)[:, 1:].mean(dtype=np.float64))
    return values * np.exp(-mean), mean


def fit_asinh_scale(values: np.ndarray) -> tuple[float, float]:
    """Fit std(asinh(x*s))=1 over all pixels, using population std.

    The shared calibration helper fits a divisor, so s is its reciprocal.
    Return the multiplier and achieved std as an independent fit diagnostic.
    """
    tensor = torch.from_numpy(values).to(torch.float64)
    with torch.inference_mode():
        divisor = fit_asinh_divisor(tensor)
        scale = 1.0 / divisor
        achieved_std = torch.asinh(tensor * scale).std(correction=0).item()
    return scale, achieved_std


def save_asinh_scales(fields: dict[int, np.ndarray], output_dir: Path,
                       prefix: str, label: str) -> None:
    """Measure the asinh multiplier before spectral normalization at each zoom."""
    fits = {z: fit_asinh_scale(fields[z]) for z in ZOOMS}
    with (output_dir / f"{prefix}_asinh_scales.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("zoom", "pixel_count", "s", "ln_s", "divisor", "achieved_std"))
        for z, (scale, achieved_std) in fits.items():
            writer.writerow((z, fields[z].size, scale, np.log(scale), 1.0 / scale, achieved_std))
    scales = np.array([fits[z][0] for z in ZOOMS])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, values, ylabel in zip(axes, (scales, np.log(scales)), ("s", "ln(s)")):
        ax.plot(ZOOMS, values, color="0.4")
        ax.scatter(ZOOMS, values, c=COLORS, zorder=3)
        for zoom, value in zip(ZOOMS, values):
            ax.annotate(f"{value:.6g}", (zoom, value), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.set(xlabel="Zoom level", ylabel=ylabel, xticks=ZOOMS)
        ax.margins(x=0.15, y=0.2)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Asinh scale before spectral normalization — {label}\n"
                 "One s per zoom: population std(asinh(x * s)) = 1 across all selected pixels")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_asinh_scales.png", dpi=150)
    plt.close(fig)


def plot_scales(scales: dict[int, float], output: Path, *,
                         ylabel="Mean ln(abs(nonzero value))", label="Residual") -> None:
    values = np.log([scales[z] for z in ZOOMS])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(ZOOMS, values, color="0.4")
    ax.scatter(ZOOMS, values, c=COLORS, zorder=3)
    for zoom, value in zip(ZOOMS, values):
        ax.annotate(f"{value:.6f}", (zoom, value), xytext=(0, 9),
                    textcoords="offset points", ha="center")
    ax.set(title=f"{label} scale by zoom level",
           xlabel="Zoom level", ylabel=ylabel, xticks=ZOOMS)
    ax.margins(x=0.15, y=0.2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_dct_normalization(means: dict[int, float], output: Path, *, label="Residual") -> None:
    """Show the actual multipliers and their log-space trend."""
    log_multipliers = -np.array([means[z] for z in ZOOMS])
    multipliers = np.exp(log_multipliers)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, values, ylabel in zip(
            axes, (multipliers, log_multipliers),
            (f"{label} multiplier: exp(−original DCT log mean)",
             f"ln({label.lower()} multiplier): −original DCT log mean")):
        ax.plot(ZOOMS, values, color="0.4")
        ax.scatter(ZOOMS, values, c=COLORS, zorder=3)
        for zoom, value in zip(ZOOMS, values):
            ax.annotate(f"{value:.6g}", (zoom, value), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.set(xlabel="Zoom level", ylabel=ylabel, xticks=ZOOMS)
        ax.margins(x=0.15, y=0.2)
        ax.grid(alpha=0.25)
    fig.suptitle("DCT normalization by zoom level — pooled across all patches and 99 non-DC cells")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_raw_std(stds: dict[int, float], output: Path, *, label="Residual", units="patch-normalized units") -> None:
    """Plot pooled population std before applying DCT normalization."""
    values = np.array([stds[z] for z in ZOOMS])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, samples, ylabel in zip(
            axes, (values, np.log(values)),
            (f"{label} population std", f"ln({label.lower()} population std)")):
        ax.plot(ZOOMS, samples, color="0.4")
        ax.scatter(ZOOMS, samples, c=COLORS, zorder=3)
        for zoom, value in zip(ZOOMS, samples):
            ax.annotate(f"{value:.6g}", (zoom, value), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.set(xlabel="Zoom level", ylabel=ylabel, xticks=ZOOMS)
        ax.margins(x=0.15, y=0.2)
        ax.grid(alpha=0.25)
    fig.suptitle(f"{label} standard deviation before DCT scaling — {units}")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def draw_dct_key(ax) -> None:
    """Use the omitted DC chart's space for the common legend and notes."""
    ax.set_axis_off()
    ax.text(0.5, 0.95, "DC (0,0) omitted\nOne DCT scale per level",
            transform=ax.transAxes, ha="center", va="top", fontsize=9)
    ax.legend(handles=[Line2D([], [], color=c, marker="o", label=f"z{z}")
                       for z, c in zip(ZOOMS, COLORS)],
              loc="lower center", ncol=2, fontsize=9, frameon=False)


def plot_dct_means(logs: dict[int, np.ndarray], output: Path, *, label="nearest-upscaling residuals") -> None:
    """Plot mean(log magnitude), matching the histogram and CSV statistics."""
    means = np.stack([logs[z].mean(axis=0) for z in ZOOMS])
    fig, axes = plt.subplots(10, 10, figsize=(28, 24), sharex=True, sharey=True)
    ac_means = means.reshape(len(ZOOMS), -1)[:, 1:]
    low, high = float(ac_means.min()), float(ac_means.max())
    padding = (high - low) * 0.1 if high > low else 0.5
    axes[0, 1].set(xlim=(min(ZOOMS) - 0.3, max(ZOOMS) + 0.3),
                   ylim=(low - padding, high + padding))
    for row in range(10):
        for col in range(10):
            ax = axes[row, col]
            if (row, col) == (0, 0):
                draw_dct_key(ax)
                continue
            values = means[:, row, col]
            ax.plot(ZOOMS, values, color="0.4", linewidth=1.2)
            ax.scatter(ZOOMS, values, c=COLORS, s=22, zorder=3)
            for zoom, value in zip(ZOOMS, values):
                ax.annotate(f"{value:.3f}", (zoom, value), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=6)
            ax.set_title(f"({row}, {col})", fontsize=9)
            ax.set_xticks(ZOOMS)
            ax.tick_params(labelsize=7)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.grid(alpha=0.25)
    fig.suptitle(f"Mean DCT log magnitude after spectral normalization — {label}\n"
                 "Cell = (vertical frequency, horizontal frequency); shared linear x/y ranges from non-DC cells only",
                 fontsize=15)
    fig.supxlabel("Zoom level")
    fig.supylabel("Mean ln(max(abs(DCT coefficient), 1e-12))")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.96))
    fig.savefig(output, dpi=150)
    plt.close(fig)


@dataclass
class DCTExtrapolation:
    """99 AC-cell trends, in row-major order with DC removed.

    Undo spectral scaling by adding the original pooled log mean. Both trends
    use only z9 and z10: log magnitude remains affine in zoom, while its
    exponential predicts geometric-mean magnitude (not mean absolute magnitude).
    """
    normalized_at_10: np.ndarray
    normalized_slope: np.ndarray
    correction_at_10: float
    correction_slope: float

    @property
    def log_at_10(self) -> np.ndarray:
        return self.normalized_at_10 + self.correction_at_10

    @property
    def log_slope(self) -> np.ndarray:
        return self.normalized_slope + self.correction_slope

    def predict_log_mean(self, zoom) -> np.ndarray:
        """Return (..., 99) log means in units before spectral normalization."""
        return self.log_at_10 + (np.asarray(zoom)[..., None] - 10) * self.log_slope


def fit_dct_extrapolation(cell_means: dict[int, np.ndarray],
                          original_means: dict[int, float]) -> DCTExtrapolation:
    """Anchor both lines to original log means, before spectral rescaling.

    Undoing scaling on spectra that were floored again does not recover these
    means. Subtract the pooled means algebraically so adding them back is exact.
    """
    mean9, mean10 = [cell_means[z].ravel()[1:] - original_means[z] for z in (9, 10)]
    return DCTExtrapolation(mean10, mean10 - mean9, original_means[10],
                            original_means[10] - original_means[9])


def plot_dct_before_normalization(means: dict[int, np.ndarray], fit: DCTExtrapolation,
                                  output: Path, *, label: str, generation: str = "") -> None:
    """Show measured log means before scaling and four discrete predictions."""
    predicted_zooms = np.arange(11, 15)
    observed = np.stack([means[z].ravel()[1:] for z in ZOOMS])
    predicted = fit.predict_log_mean(predicted_zooms)
    combined = np.concatenate((observed, predicted))
    low, high = float(combined.min()), float(combined.max())
    padding = (high - low) * 0.1 if high > low else 0.5
    fig, axes = plt.subplots(10, 10, figsize=(28, 24), sharex=True, sharey=True)
    axes[0, 1].set(xlim=(6.7, 14.3), ylim=(low - padding, high + padding))
    key = axes[0, 0]
    key.set_axis_off()
    key.text(0.5, 0.95, "DC (0,0) omitted\nBefore spectral normalization",
             transform=key.transAxes, ha="center", va="top", fontsize=9)
    handles = [Line2D([], [], color=c, marker="o", linestyle="", label=f"z{z} measured")
               for z, c in zip(ZOOMS, COLORS)]
    handles.append(Line2D([], [], color="black", marker="x", linestyle="--", label="z11–z14 predicted"))
    key.legend(handles=handles, loc="lower center", fontsize=8, frameon=False)
    for index in range(99):
        row, col = divmod(index + 1, 10)
        ax = axes[row, col]
        measured, forecast = observed[:, index], predicted[:, index]
        ax.plot(ZOOMS, measured, color="0.5", linewidth=1)
        ax.scatter(ZOOMS, measured, c=COLORS, s=22, zorder=3)
        ax.plot(np.arange(10, 15), np.concatenate(([fit.log_at_10[index]], forecast)),
                color="black", linestyle="--", linewidth=1)
        ax.scatter(predicted_zooms, forecast, color="black", marker="x", s=22, zorder=3)
        for zoom, value in zip((*ZOOMS, *predicted_zooms), (*measured, *forecast)):
            ax.annotate(f"{value:.3f}", (zoom, value), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=6)
        ax.set_title(f"({row}, {col})", fontsize=9)
        ax.set_xticks((*ZOOMS, *predicted_zooms))
        ax.tick_params(labelsize=6)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Mean DCT log magnitude before spectral normalization — {label}\n"
                 "Measured z7–z10; z11–z14 predicted from z9–z10; shared linear axes; DC omitted\n"
                 f"Generation: {generation}")
    fig.supxlabel("Zoom level")
    fig.supylabel("Mean ln(max(abs(DCT coefficient), 1e-12)) before spectral normalization")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def save_dct_extrapolation(cell_means: dict[int, np.ndarray], original_means: dict[int, float],
                           output_dir: Path, prefix: str, label: str, *, generation: str = "",
                           predictions_path: Path | None = None) -> None:
    """Save per-cell functions, z11–z20 predictions, and both prediction views."""
    fit = fit_dct_extrapolation(cell_means, original_means)
    with (output_dir / f"{prefix}_dct_plot_points.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("generation", "zoom", "row", "col", "kind", "mean_log_magnitude"))
        for zoom in range(7, 21):
            measured = zoom in cell_means
            points = cell_means[zoom].ravel()[1:] if measured else fit.predict_log_mean(zoom)
            for index, value in enumerate(points):
                row, col = divmod(index + 1, 10)
                writer.writerow((generation, zoom, row, col, "measured" if measured else "predicted", value))
    with (output_dir / f"{prefix}_dct_fits.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row", "col", "normalized_log_at_10", "normalized_log_slope",
                         "normalization_log_at_10", "normalization_log_slope",
                         "log_at_10", "log_slope"))
        for index in range(99):
            row, col = divmod(index + 1, 10)
            writer.writerow((row, col, fit.normalized_at_10[index], fit.normalized_slope[index],
                             fit.correction_at_10, fit.correction_slope,
                             fit.log_at_10[index], fit.log_slope[index]))
    predictions_path = predictions_path or output_dir / f"{prefix}_dct_predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=predictions_path.parent) as temp_dir:
        temporary_path = Path(temp_dir) / predictions_path.name
        with temporary_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("zoom", "row", "col", "predicted_log_mean", "geometric_mean_magnitude"))
            for zoom in range(11, 21):
                predictions = fit.predict_log_mean(zoom)
                for index, value in enumerate(predictions):
                    row, col = divmod(index + 1, 10)
                    writer.writerow((zoom, row, col, value, np.exp(value)))
        temporary_path.replace(predictions_path)

    observed = np.stack([cell_means[z].ravel()[1:] for z in ZOOMS])
    zooms = np.linspace(9, 20, 100)
    predictions = fit.predict_log_mean(zooms)
    for magnitude in (False, True):
        fig, axes = plt.subplots(10, 10, figsize=(28, 24), sharex=True)
        draw_dct_key(axes[0, 0])
        for index in range(99):
            row, col = divmod(index + 1, 10)
            ax = axes[row, col]
            measured, predicted = observed[:, index], predictions[:, index]
            if magnitude:
                measured, predicted = np.exp(measured), np.exp(predicted)
            ax.scatter(ZOOMS, measured, c=COLORS, s=18, zorder=3)
            for zoom, value in zip(ZOOMS, measured):
                ax.annotate(f"{value:.3g}" if magnitude else f"{value:.3f}",
                            (zoom, value), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=6)
            ax.plot(zooms, predicted, color="0.4", linewidth=1.2)
            ax.axvline(10, color="0.7", linestyle=":", linewidth=0.8)
            ax.set_title(f"({row}, {col})", fontsize=9)
            ax.set_xticks((7, 10, 15, 20))
            ax.tick_params(labelsize=6)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.grid(alpha=0.25)
        quantity = "Geometric-mean DCT magnitude" if magnitude else "Mean DCT log magnitude"
        fig.suptitle(f"{quantity} before spectral normalization — {label}\n"
                     "z9–z10 cell fit + z9–z10 inverse-scale fit; z11–z20 extrapolated; DC omitted\n"
                     f"Generation: {generation}")
        fig.supxlabel("Zoom level")
        fig.supylabel("exp(predicted mean log magnitude)" if magnitude else "Predicted mean ln(abs(DCT))")
        fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
        suffix = "magnitude_predictions" if magnitude else "log_predictions"
        fig.savefig(output_dir / f"{prefix}_dct_{suffix}.png", dpi=150)
        plt.close(fig)


def save_plots(fields: dict[int, np.ndarray], output_dir: Path, bins: int, *, source="residual",
               predictions_path: Path | None = None) -> None:
    label = "Mean-centered z0-normalized patches" if source == "raw" else "Nearest-upscaling residuals"
    prefix = "raw" if source == "raw" else "residual"
    units = "shared z0-normalized units" if source == "raw" else "patch-normalized units"
    output_dir.mkdir(parents=True, exist_ok=True)
    generation = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    save_asinh_scales(fields, output_dir, prefix, label)
    original_cell_means = {z: dct_log_magnitudes(x).mean(axis=0) for z, x in fields.items()}
    raw_stds = {z: float(x.std(ddof=0)) for z, x in fields.items()}
    plot_raw_std(raw_stds, output_dir / f"{prefix}_raw_std.png", label=label, units=units)
    normalized = {z: normalize_dct(x) for z, x in fields.items()}
    fields = {z: result[0] for z, result in normalized.items()}
    original_dct_means = {z: result[1] for z, result in normalized.items()}
    plot_dct_normalization(original_dct_means, output_dir / f"{prefix}_dct_normalization.png", label=label)
    logs = {z: dct_log_magnitudes(x) for z, x in fields.items()}
    plot_dct_before_normalization(original_cell_means, fit_dct_extrapolation(original_cell_means, original_dct_means),
                                   output_dir / f"{prefix}_dct_means_before_normalization.png",
                                   label=label, generation=generation)
    save_dct_extrapolation(original_cell_means, original_dct_means, output_dir, prefix, label,
                           generation=generation, predictions_path=predictions_path)
    stds = {z: float(x.std(ddof=0)) for z, x in fields.items()}
    zero_counts = {z: int(np.count_nonzero(x == 0)) for z, x in fields.items()}
    pixel_logs = {z: pixel_log_magnitudes(x) for z, x in fields.items()}
    scales = {z: float(np.exp(x.mean())) for z, x in pixel_logs.items()}
    plot_scales(scales, output_dir / f"{prefix}_log_scale.png", label=label)
    plot_scales(stds, output_dir / f"{prefix}_log_std.png",
                         ylabel="ln(population std after DCT scaling)", label=label)
    with (output_dir / f"{prefix}_scales.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("zoom", "count", "zero_count", "geometric_scale", "mean_log_abs",
                         "std", "ln_std", "mean", "original_dct_log_mean",
                         f"{prefix}_multiplier", "scaled_dct_log_mean", "raw_std", "raw_ln_std"))
        for z in ZOOMS:
            x = fields[z]
            writer.writerow((z, x.size, zero_counts[z], scales[z], pixel_logs[z].mean(),
                             stds[z], np.log(stds[z]), x.mean(), original_dct_means[z],
                             np.exp(-original_dct_means[z]), logs[z].reshape(len(x), -1)[:, 1:].mean(),
                             raw_stds[z], np.log(raw_stds[z])))
    counts = ", ".join(f"z{z}: {len(fields[z]):,}" for z in ZOOMS)
    fig, ax = plt.subplots(figsize=(13, 7))
    draw_histograms(ax, pixel_logs, bins)
    ax.set(title=f"Log magnitudes of spectrally scaled {label.lower()} — {counts}\n"
                 f"Exact zeros omitted (counts in {prefix}_scales.csv)",
           xlabel="ln(abs(nonzero value))", ylabel="Probability density")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / ("raw_patches.png" if source == "raw" else "residuals.png"), dpi=150)
    plt.close(fig)

    plot_dct_means(logs, output_dir / f"{prefix}_dct_means_after_spectral_normalization.png", label=label.lower())
    fig, axes = plt.subplots(10, 10, figsize=(32, 28))
    for row in range(10):
        for col in range(10):
            ax = axes[row, col]
            if (row, col) == (0, 0):
                draw_dct_key(ax)
                continue
            draw_histograms(ax, {z: x[:, row, col] for z, x in logs.items()}, bins,
                            compact=True)
            ax.set_title(f"({row}, {col})", fontsize=9)
            ax.tick_params(labelsize=6)
    fig.suptitle(f"Orthonormal DCT-II of spectrally scaled {label.lower()} — {counts}\n"
                 "Cell = (vertical frequency, horizontal frequency); full non-DC ranges; DC omitted",
                 fontsize=15)
    fig.supxlabel("ln(max(abs(DCT coefficient), 1e-12)); annotations: min / max / mean")
    fig.supylabel("Probability density (each histogram has unit area)")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
    fig.savefig(output_dir / f"{prefix}_dct.png", dpi=150)
    plt.close(fig)
    with (output_dir / "statistics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("distribution", "zoom", "row", "col", "count", "min", "max", "mean"))
        for z in ZOOMS:
            x = pixel_logs[z]
            writer.writerow((f"ln_abs_{prefix}", z, "", "", x.size, x.min(), x.max(), x.mean()))
            for row in range(10):
                for col in range(10):
                    x = logs[z][:, row, col]
                    writer.writerow(("ln_abs_dct", z, row, col, x.size, x.min(), x.max(), x.mean()))
    print(f"Saved plots and statistics to {output_dir}")


def main(default_source="raw") -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("raw", "residual"), default=default_source)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_ETOPO_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-patches", type=int, default=2_000_000)
    parser.add_argument("--selected-patches", type=int, default=125_000)
    parser.add_argument("--elevation-bins", type=int, default=100)
    parser.add_argument("--bins", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_patches, args.selected_patches, args.elevation_bins, args.bins) <= 0:
        parser.error("Patch counts and bin counts must be positive")
    if args.selected_patches > args.max_patches:
        parser.error("--selected-patches must not exceed --max-patches")
    rng = np.random.default_rng(args.seed)
    with torch.inference_mode():
        fields = {z: prepare_patches(load_patches(args.base_dir, z, args.max_patches,
                                     args.selected_patches, args.elevation_bins, rng), args.source) for z in ZOOMS}
    output_dir = args.output_dir or DEFAULT_RUNS_DIR / f"{args.source}_dct_histograms"
    predictions_path = RAW_DCT_PREDICTIONS_PATH if args.source == "raw" and args.output_dir is None else None
    save_plots(fields, output_dir, args.bins, source=args.source, predictions_path=predictions_path)


if __name__ == "__main__":
    main()
