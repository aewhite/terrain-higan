"""One-off z8–z10 DCT comparison on normalized 10x10 elevation patches.

Run: python -m terrain_higan.etopo.plot_dct_histograms
Defaults to the first 2,000,000 patches per zoom in sorted shard order (not a
random sample). --max-patches controls this cap. The shared normalize_elevation
transform is applied before the DCT. No patch-mean subtraction is applied, so
cell (0, 0) includes normalized mean elevation.
Cell (0, 0) overlays signed linear DCT coefficients for z8, z9, and z10.
Other cells use ln(abs(DCT)), flooring magnitudes at 1e-12 before taking the
natural log. Log histograms span -20 to 5; excluded
fractions are noted in the figure. Each visible histogram is independently
normalized to unit area. Cell (0, 0) retains its full linear range.
A companion CSV reports mean log magnitudes for z9 and z10, their difference
(z10 minus z9), and a z11 extrapolation assuming the same log-space shift.
These statistics include all coefficients with the same 1e-12 magnitude floor,
including cell (0, 0), independently of the histogram display limits.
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

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.paths import DEFAULT_RUNS_DIR

PATCH_SIZE = 10
ZOOMS = (8, 9, 10)
MAGNITUDE_FLOOR = 1e-12
LOG_MIN = -20.0
LOG_MAX = 5.0


def dct_coefficients(patches: np.ndarray) -> np.ndarray:
    """Signed orthonormal DCT-II coefficients over both spatial axes."""
    positions = np.arange(PATCH_SIZE) + 0.5
    frequencies = np.arange(PATCH_SIZE)[:, None]
    basis = np.cos(np.pi / PATCH_SIZE * frequencies * positions)
    basis *= np.sqrt(2 / PATCH_SIZE)
    basis[0] /= np.sqrt(2)
    coefficients = basis @ patches.astype(np.float64) @ basis.T
    return coefficients.astype(np.float32)


def load_coefficients(base_dir: Path, zoom: int, max_patches: int) -> np.ndarray:
    directory = base_dir / f"z{zoom}" / "10x10"
    shards = sorted(directory.glob("shard-*"))
    if not shards:
        raise FileNotFoundError(f"No ETOPO shards found in {directory}")
    chunks = []
    count = 0
    for shard in shards:
        if shard.stat().st_size % (PATCH_SIZE**2 * 4):
            raise ValueError(f"Shard does not contain complete float32 10x10 patches: {shard}")
        if shard.stat().st_size == 0:
            continue
        patches = np.memmap(shard, dtype=np.float32, mode="r").reshape(-1, 10, 10)
        take = min(len(patches), max_patches - count)
        for start in range(0, take, 4096):
            normalized = normalize_elevation(patches[start:min(start + 4096, take)])
            chunks.append(dct_coefficients(normalized))
        count += take
        if count == max_patches:
            break
    if not chunks:
        raise ValueError(f"No patches in {directory}")
    print(f"z{zoom}: {count:,} patches", flush=True)
    return np.concatenate(chunks)


def plot_histograms(values: dict[int, np.ndarray], output: Path, bins: int) -> None:
    """Plot signed linear DC coefficients and natural-log AC magnitudes."""
    fig, axes = plt.subplots(10, 10, figsize=(26, 22))
    colors = ("tab:blue", "tab:orange", "tab:green")
    excluded = {z: 0 for z in ZOOMS}
    for row in range(10):
        for col in range(10):
            ax = axes[row, col]
            samples = [values[z][:, row, col] for z in ZOOMS]
            if (row, col) != (0, 0):
                samples = [np.log(np.maximum(np.abs(sample), MAGNITUDE_FLOOR))
                           for sample in samples]
                for zoom, sample in zip(ZOOMS, samples):
                    excluded[zoom] += np.count_nonzero((sample < LOG_MIN) | (sample > LOG_MAX))
            if (row, col) == (0, 0):
                low = min(float(sample.min()) for sample in samples)
                high = max(float(sample.max()) for sample in samples)
                if high == low:
                    low, high = low - 0.5, high + 0.5
            else:
                low, high = LOG_MIN, LOG_MAX
            edges = np.linspace(low, high, bins + 1)
            for zoom, sample, color in zip(ZOOMS, samples, colors):
                visible = sample[(sample >= low) & (sample <= high)]
                ax.hist(visible, bins=edges, density=bool(len(visible)), histtype="step",
                        color=color, linewidth=1.2, label=f"z{zoom}")
            ax.set_xlim(low, high)
            title = "(0, 0) — signed linear" if (row, col) == (0, 0) else f"({row}, {col})"
            ax.set_title(title, fontsize=9)
            ax.tick_params(labelsize=6)
    handles = [Line2D([], [], color=color, linewidth=3, label=f"z{zoom}")
               for zoom, color in zip(ZOOMS, colors)]
    fig.legend(handles=handles, title="Zoom level", loc="upper center",
               bbox_to_anchor=(0.5, 0.955), ncol=3, fontsize=14,
               title_fontsize=12, frameon=False)
    counts = ", ".join(f"z{z}: {len(values[z]):,}" for z in ZOOMS)
    omitted = ", ".join(f"z{z}: {excluded[z] / (len(values[z]) * 99):.3%}" for z in ZOOMS)
    fig.suptitle(f"Orthonormal 2D DCT-II of normalized elevations — {counts}\n"
                 "Cell = (vertical frequency, horizontal frequency); log range: −20 to 5\n"
                 f"AC coefficients outside [−20, 5] omitted: {omitted}",
                 fontsize=14)
    fig.supxlabel("ln(max(abs(DCT coefficient), 1e-12)); cell (0, 0): signed DCT coefficient (normalized elevation)")
    fig.supylabel("Probability density (each histogram has unit area)")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")


def report_log_mean_changes(values: dict[int, np.ndarray], output: Path) -> None:
    """Report mean(log magnitude) changes and extrapolate one more zoom step."""
    records = []
    differences = np.empty((PATCH_SIZE, PATCH_SIZE))
    predictions = np.empty_like(differences)
    for row in range(PATCH_SIZE):
        for col in range(PATCH_SIZE):
            means = []
            for zoom in (9, 10):
                magnitudes = np.maximum(np.abs(values[zoom][:, row, col]), MAGNITUDE_FLOOR)
                means.append(float(np.log(magnitudes).mean(dtype=np.float64)))
            mean9, mean10 = means
            difference = mean10 - mean9
            predicted11 = mean10 + difference
            differences[row, col] = difference
            predictions[row, col] = predicted11
            records.append((row, col, mean9, mean10, difference, predicted11))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(("row", "col", "mean_log_z9", "mean_log_z10",
                         "delta_z10_minus_z9", "predicted_mean_log_z11"))
        writer.writerows(records)
    print("Mean ln(max(abs(DCT), 1e-12)); all coefficients, including (0, 0), without plot clipping.")
    print("Log-mean difference (z10 minus z9), rows/columns = DCT frequencies:")
    print(np.array2string(differences, precision=3, suppress_small=True, max_line_width=120))
    print("Predicted z11 log mean (z10 mean + difference; assumes the same shift next zoom):")
    print(np.array2string(predictions, precision=3, suppress_small=True, max_line_width=120))
    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_ETOPO_BASE_DIR)
    parser.add_argument("--output", type=Path,
                        default=DEFAULT_RUNS_DIR / "dct_histograms" / "z8_z10.png")
    parser.add_argument("--max-patches", type=int, default=2_000_000,
                        help="Maximum patches per zoom, in sorted shard order (default: 2000000)")
    parser.add_argument("--bins", type=int, default=60)
    args = parser.parse_args()
    if args.max_patches <= 0 or args.bins <= 0:
        parser.error("--max-patches and --bins must be positive")
    values = {z: load_coefficients(args.base_dir, z, args.max_patches) for z in ZOOMS}
    report_log_mean_changes(values, args.output.with_suffix(".csv"))
    plot_histograms(values, args.output, args.bins)


if __name__ == "__main__":
    main()
