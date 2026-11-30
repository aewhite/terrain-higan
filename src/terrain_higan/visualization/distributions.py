from pathlib import Path

import numpy as np

from terrain_higan.etopo.distributions import Distribution, PatchMeanAnalysis

def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _draw_distribution(
    axis, distribution: Distribution, *, label: str, color: str = "#206e82", percent: bool = False,
    log_scale: bool = False, positive: bool = False,
) -> None:
    histogram = distribution.histogram
    count = histogram.counts.sum()
    if not count:
        axis.text(0.5, 0.5, "No observations", ha="center", va="center", transform=axis.transAxes)
        return
    occupied = np.flatnonzero(histogram.counts)
    start, stop = occupied[0], occupied[-1] + 1
    edges = histogram.edges[start:stop + 1]
    counts = histogram.counts[start:stop]
    # Log-spaced bins near zero have tiny widths; show their mass, not a density spike.
    heights = 100 * counts / count if percent else counts / (count * np.diff(edges))
    if log_scale:
        heights = np.where(counts > 0, heights, np.nan)
        if positive:
            omitted = counts[edges[:-1] <= 0].sum()
            heights = np.where(edges[:-1] > 0, heights, np.nan)
            if omitted:
                axis.text(0.03, 0.03, f"{label}: {omitted:,} observations in bins touching zero omitted",
                          transform=axis.transAxes, fontsize=7)
    # Report actual extrema, including observations outside the plotted bin range.
    bounds = f"min={_format(distribution.moments.minimum)}, max={_format(distribution.moments.maximum)}"
    axis.stairs(heights, edges, baseline=None if log_scale else 0,
                alpha=0.65, color=color, label=f"{label} ({bounds})")
    axis.set_ylabel("Observations per bin (%)" if percent else "Density")
    axis.grid(alpha=0.2)


def _set_distribution_scale(axis, distribution: Distribution, xscale: str) -> None:
    """Use occupied bins from this population, while keeping shared bins for aggregation."""
    histogram = distribution.histogram
    occupied = np.flatnonzero(histogram.counts)
    if not len(occupied):
        axis.set_xscale(xscale)
        if xscale != "linear":
            axis.set_yscale("log")
            axis.set_ylim(0.1, 100)
        return
    low, high = histogram.edges[occupied[0]], histogram.edges[occupied[-1] + 1]
    if xscale == "log":
        positive = occupied[histogram.edges[occupied] > 0]
        if not len(positive):
            axis.set(xscale="log", yscale="log", xlim=(1e-8, 1), ylim=(0.1, 100))
            axis.text(0.5, 0.5, "No positive bins", transform=axis.transAxes, ha="center")
            return
        low = histogram.edges[positive[0]]
    if xscale == "symlog":
        extent = max(abs(low), abs(high))
        linthresh = extent * 1e-3
        axis.set_xscale("symlog", linthresh=linthresh)
        axis.set_xlim(low, high)
        axis.set_xticks([value for value in axis.get_xticks() if value == 0 or abs(value) >= linthresh])
    else:
        axis.set_xscale(xscale)
    axis.set_xlim(low, high)
    if xscale != "linear":
        axis.set_yscale("log")


def write_patch_mean_chart(axis, analysis: PatchMeanAnalysis, *, title: str) -> None:
    """Draw one empirical histogram and smoothed PDF using normalized-elevation means."""
    _draw_distribution(axis, analysis.distribution, label="Empirical histogram")
    grid, density = analysis.pdf.numpy()
    axis.plot(grid, density, color="#b34f43", linewidth=1.6, label="Gaussian-smoothed PDF")
    axis.axvline(analysis.distribution.moments.mean, color="#43835d", linestyle="--", label="Mean")
    axis.set(title=title, xlabel="Mean normalized elevation")
    axis.legend()


def save_patch_mean_chart(analysis: PatchMeanAnalysis, path: Path, *, title: str) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(10, 6))
    write_patch_mean_chart(axis, analysis, title=title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _format(value) -> str:
    return "N/A" if value is None else f"{value:.6g}"
