"""One-off elevation-balanced z7–z10 nearest-upscaling residual diagnostics.

Run: python -m terrain_higan.etopo.plot_residual_histograms
Uniformly sample 2M raw-meter patches per level without replacement, discard
exactly flat patches, then select 125,000 without replacement across 100 equal-width
patch-mean elevation bins. Sparse bins are exhausted and unused quotas redistributed.
Normalize each patch using its population std, average-pool 2x, then nearest-upsample
2x. Subtract that baseline from the normalized patch.
Before DCT scaling, pool all residual pixels within each level to compute the
population std. residual_raw_std.png plots that std and its natural log;
residual_scales.csv records these as raw_std and raw_ln_std. These residuals
are in patch-normalized units, not meters.
For each level compute m = mean(ln(max(abs(DCT(residual)), 1e-12))) across all
patches and all 100 frequency cells, including DC. Multiply every residual by
exp(-m), then recompute DCTs and log magnitudes for the scaled plots and statistics.
This applies one scalar per level, preserving relative frequency amplitudes.
The log floor can prevent exact zero centering for zero/very small coefficients;
residual_scales.csv records both the original and achieved pooled DCT log means.
residual_dct_normalization.png plots each level's multiplier and its natural log.
Exact zeros are excluded from residual log statistics/histograms (their counts
are recorded in the CSV). residual_log_scale.png plots mean log magnitude
against zoom; residual_log_std.png plots ln(std) after DCT scaling.
residual_scales.csv records the residual scales and statistics.
residuals.png shows ln(abs(residual)) for nonzero values;
the 10x10 residual_dct.png grid shows ln(max(abs(orthonormal DCT-II), 1e-12))
for the 99 non-DC coefficients. Both DCT grids use cell (0, 0) for plot notes
and the zoom legend instead of a DC chart.
Each histogram has unit area and reports min/max/mean in its plotted units.
The companion residual_dct_means.png grid plots mean log magnitude against zoom
for each non-DC cell, with shared linear x/y scales and ranges determined only
from the 99 non-DC cells. The CSV retains DC statistics.
Statistics are also saved as CSV. No dataset calibration artifacts are required.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from torch.nn import functional as F

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.etopo.dct_scaling import dct_coefficients
from terrain_higan.etopo.sampling import sample_patches, balanced_indices
from terrain_higan.models.upscaling import upscale_input_map_2x
from terrain_higan.paths import DEFAULT_RUNS_DIR

ZOOMS = (7, 8, 9, 10)
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red")
MAGNITUDE_FLOOR = 1e-12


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


def load_residuals(base_dir: Path, zoom: int, candidates: int, selected: int,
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
    return normalized_residuals(patches[indices])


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


def residual_log_magnitudes(residuals: np.ndarray) -> np.ndarray:
    """Exact zeros have no finite log magnitude; retain every nonzero value."""
    return np.log(np.abs(residuals[residuals != 0]))


def dct_log_magnitudes(residuals: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(np.abs(dct_coefficients(residuals)), MAGNITUDE_FLOOR))


def normalize_residual_dct(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """Apply one scalar from the pooled log-DCT mean, including DC."""
    mean = float(dct_log_magnitudes(residuals).mean(dtype=np.float64))
    return residuals * np.exp(-mean), mean


def plot_residual_scales(scales: dict[int, float], output: Path, *,
                         ylabel="Mean ln(abs(nonzero residual))") -> None:
    values = np.log([scales[z] for z in ZOOMS])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(ZOOMS, values, color="0.4")
    ax.scatter(ZOOMS, values, c=COLORS, zorder=3)
    for zoom, value in zip(ZOOMS, values):
        ax.annotate(f"{value:.6f}", (zoom, value), xytext=(0, 9),
                    textcoords="offset points", ha="center")
    ax.set(title="Residual scale by zoom level",
           xlabel="Zoom level", ylabel=ylabel, xticks=ZOOMS)
    ax.margins(x=0.15, y=0.2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_dct_normalization(means: dict[int, float], output: Path) -> None:
    """Show the actual residual multipliers and their log-space trend."""
    log_multipliers = -np.array([means[z] for z in ZOOMS])
    multipliers = np.exp(log_multipliers)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, values, ylabel in zip(
            axes, (multipliers, log_multipliers),
            ("Residual multiplier: exp(−original DCT log mean)",
             "ln(residual multiplier): −original DCT log mean")):
        ax.plot(ZOOMS, values, color="0.4")
        ax.scatter(ZOOMS, values, c=COLORS, zorder=3)
        for zoom, value in zip(ZOOMS, values):
            ax.annotate(f"{value:.6g}", (zoom, value), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.set(xlabel="Zoom level", ylabel=ylabel, xticks=ZOOMS)
        ax.margins(x=0.15, y=0.2)
        ax.grid(alpha=0.25)
    fig.suptitle("DCT normalization by zoom level — pooled across all patches and 100 cells")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_raw_residual_std(stds: dict[int, float], output: Path) -> None:
    """Plot pooled population std before applying any residual normalization."""
    values = np.array([stds[z] for z in ZOOMS])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, samples, ylabel in zip(
            axes, (values, np.log(values)),
            ("Residual population std", "ln(residual population std)")):
        ax.plot(ZOOMS, samples, color="0.4")
        ax.scatter(ZOOMS, samples, c=COLORS, zorder=3)
        for zoom, value in zip(ZOOMS, samples):
            ax.annotate(f"{value:.6g}", (zoom, value), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.set(xlabel="Zoom level", ylabel=ylabel, xticks=ZOOMS)
        ax.margins(x=0.15, y=0.2)
        ax.grid(alpha=0.25)
    fig.suptitle("Residual standard deviation before DCT scaling — patch-normalized units")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def draw_dct_key(ax) -> None:
    """Use the omitted DC chart's space for the common legend and notes."""
    ax.set_axis_off()
    ax.text(0.5, 0.95, "DC (0,0) omitted\nNearest upscaling\nOne DCT scale per level",
            transform=ax.transAxes, ha="center", va="top", fontsize=9)
    ax.legend(handles=[Line2D([], [], color=c, marker="o", label=f"z{z}")
                       for z, c in zip(ZOOMS, COLORS)],
              loc="lower center", ncol=2, fontsize=9, frameon=False)


def plot_dct_means(logs: dict[int, np.ndarray], output: Path) -> None:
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
    fig.suptitle("Mean DCT log magnitude of spectrally scaled nearest-upscaling residuals\n"
                 "Cell = (vertical frequency, horizontal frequency); shared linear x/y ranges from non-DC cells only",
                 fontsize=15)
    fig.supxlabel("Zoom level")
    fig.supylabel("Mean ln(max(abs(DCT coefficient), 1e-12))")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.96))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def save_plots(residuals: dict[int, np.ndarray], output_dir: Path, bins: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_stds = {z: float(x.std(ddof=0)) for z, x in residuals.items()}
    plot_raw_residual_std(raw_stds, output_dir / "residual_raw_std.png")
    normalized = {z: normalize_residual_dct(x) for z, x in residuals.items()}
    residuals = {z: result[0] for z, result in normalized.items()}
    original_dct_means = {z: result[1] for z, result in normalized.items()}
    plot_dct_normalization(original_dct_means, output_dir / "residual_dct_normalization.png")
    logs = {z: dct_log_magnitudes(x) for z, x in residuals.items()}
    stds = {z: float(x.std(ddof=0)) for z, x in residuals.items()}
    zero_counts = {z: int(np.count_nonzero(x == 0)) for z, x in residuals.items()}
    log_residuals = {z: residual_log_magnitudes(x) for z, x in residuals.items()}
    scales = {z: float(np.exp(x.mean())) for z, x in log_residuals.items()}
    plot_residual_scales(scales, output_dir / "residual_log_scale.png")
    plot_residual_scales(stds, output_dir / "residual_log_std.png",
                         ylabel="ln(residual population std after DCT scaling)")
    with (output_dir / "residual_scales.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("zoom", "count", "zero_count", "geometric_scale", "mean_log_abs",
                         "std", "ln_std", "mean", "original_dct_log_mean",
                         "residual_multiplier", "scaled_dct_log_mean", "raw_std", "raw_ln_std"))
        for z in ZOOMS:
            x = residuals[z]
            writer.writerow((z, x.size, zero_counts[z], scales[z], log_residuals[z].mean(),
                             stds[z], np.log(stds[z]), x.mean(), original_dct_means[z],
                             np.exp(-original_dct_means[z]), logs[z].mean(),
                             raw_stds[z], np.log(raw_stds[z])))
    counts = ", ".join(f"z{z}: {len(residuals[z]):,}" for z in ZOOMS)
    fig, ax = plt.subplots(figsize=(13, 7))
    draw_histograms(ax, log_residuals, bins)
    ax.set(title=f"Log magnitudes of spectrally scaled nearest-upscaling residuals — {counts}\n"
                 "Exact zeros omitted (counts in residual_scales.csv)",
           xlabel="ln(abs(nonzero residual))", ylabel="Probability density")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=150)
    plt.close(fig)

    plot_dct_means(logs, output_dir / "residual_dct_means.png")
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
    fig.suptitle(f"Orthonormal DCT-II of spectrally scaled nearest-upscaling residuals — {counts}\n"
                 "Cell = (vertical frequency, horizontal frequency); full non-DC ranges; DC omitted",
                 fontsize=15)
    fig.supxlabel("ln(max(abs(DCT coefficient), 1e-12)); annotations: min / max / mean")
    fig.supylabel("Probability density (each histogram has unit area)")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
    fig.savefig(output_dir / "residual_dct.png", dpi=150)
    plt.close(fig)
    with (output_dir / "statistics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("distribution", "zoom", "row", "col", "count", "min", "max", "mean"))
        for z in ZOOMS:
            x = log_residuals[z]
            writer.writerow(("ln_abs_residual", z, "", "", x.size, x.min(), x.max(), x.mean()))
            for row in range(10):
                for col in range(10):
                    x = logs[z][:, row, col]
                    writer.writerow(("ln_abs_dct", z, row, col, x.size, x.min(), x.max(), x.mean()))
    print(f"Saved plots and statistics to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_ETOPO_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUNS_DIR / "residual_histograms")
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
        residuals = {z: load_residuals(args.base_dir, z, args.max_patches,
                                     args.selected_patches, args.elevation_bins, rng) for z in ZOOMS}
    save_plots(residuals, args.output_dir, args.bins)


if __name__ == "__main__":
    main()
