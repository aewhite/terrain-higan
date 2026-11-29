"""Research distributions and fit asinh scales for ETOPO patches."""
from __future__ import annotations

import argparse
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR, _discover_shards, iter_raw_patch_batches
from terrain_higan.etopo.normalization import (
    apply_sin_cos_filters_at_frequencies,
    denormalize_elevation,
    normalize_elevation,
)
from terrain_higan.etopo.sampling import evaluate_patch_mean_pdf
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.paths import DEFAULT_DATA_DIR
from terrain_higan.training.patch_calibration import (
    ASINH_TARGET_PEAK,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SAMPLE_SIZE,
    NOISE_SEED,
    NOISE_STD_M,
    AsinhFit,
    SinCosCalibration,
    SinCosStepStats,
    add_patch_noise,
    fit_patch_asinh,
    iter_patch_components,
    pooled_patch_std,
)

ANALYSIS_Z_LEVELS = range(11)
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR / "analysis"
DEFAULT_GRID_SIZE = 4096
HISTOGRAM_CHUNK_VALUES = 4_194_304
ELEVATION_BINS = np.linspace(-8, 8, 257)
RESIDUAL_BINS = np.concatenate(
    (-np.geomspace(1e3, 1e-8, 140), [0.0], np.geomspace(1e-8, 1e3, 140))
)


@dataclass
class Moments:
    count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None

    def update(self, values: torch.Tensor) -> None:
        if not values.numel():
            return
        minimum, maximum = torch.aminmax(values)
        self.merge(Moments(values.numel(), minimum.item(), maximum.item(), values.double().mean().item()))

    def merge(self, other: Moments) -> None:
        if not other.count:
            return
        if not self.count:
            self.count, self.minimum, self.maximum, self.mean = (
                other.count, other.minimum, other.maximum, other.mean,
            )
            return
        count = self.count + other.count
        self.mean += (other.mean - self.mean) * other.count / count
        self.count = count
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)


@dataclass
class Histogram:
    edges: np.ndarray
    counts: np.ndarray
    below_range: int = 0
    above_range: int = 0

    @classmethod
    def empty(cls, edges: np.ndarray) -> Histogram:
        return cls(edges.copy(), np.zeros(len(edges) - 1, dtype=np.int64))

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().flatten()
        edges = torch.as_tensor(self.edges, device=values.device)
        # Calibration samples can contain 200 million pixels; bound the index buffers.
        for chunk in values.split(HISTOGRAM_CHUNK_VALUES):
            chunk = chunk.double()
            indices = (torch.bucketize(chunk, edges, right=True) - 1).clamp(0, len(self.counts) - 1)
            self.counts += torch.bincount(indices, minlength=len(self.counts)).cpu().numpy()
            self.below_range += int((chunk < edges[0]).sum().item())
            self.above_range += int((chunk > edges[-1]).sum().item())

    def merge(self, other: Histogram) -> None:
        if not np.array_equal(self.edges, other.edges):
            raise ValueError("Cannot merge histograms with different bin edges")
        self.counts += other.counts
        self.below_range += other.below_range
        self.above_range += other.above_range


@dataclass
class Distribution:
    moments: Moments
    histogram: Histogram

    @classmethod
    def empty(cls, edges: np.ndarray) -> Distribution:
        return cls(Moments(), Histogram.empty(edges))

    def update(self, values: torch.Tensor) -> None:
        self.moments.update(values)
        self.histogram.update(values)

    def merge(self, other: Distribution) -> None:
        self.moments.merge(other.moments)
        self.histogram.merge(other.histogram)


@dataclass
class PatchStats:
    patch_count: int = 0
    flat_patch_count: int = 0
    elevation_m: Moments = field(default_factory=Moments)
    elevation: Distribution = field(default_factory=lambda: Distribution.empty(ELEVATION_BINS))
    patch_means: Distribution = field(default_factory=lambda: Distribution.empty(ELEVATION_BINS))
    source_deviations: Distribution = field(default_factory=lambda: Distribution.empty(RESIDUAL_BINS))
    training_residuals: Distribution = field(default_factory=lambda: Distribution.empty(RESIDUAL_BINS))

    def merge(self, other: PatchStats) -> None:
        self.patch_count += other.patch_count
        self.flat_patch_count += other.flat_patch_count
        self.elevation_m.merge(other.elevation_m)
        for name in ("elevation", "patch_means", "source_deviations", "training_residuals"):
            getattr(self, name).merge(getattr(other, name))


@dataclass
class PatchMeanAnalysis:
    distribution: Distribution
    pdf: torch.Tensor


@dataclass
class AsinhAnalysis:
    fit: AsinhFit
    histogram: Histogram


@dataclass
class PatchComponentAnalysis:
    structure: AsinhAnalysis | None
    residual: AsinhAnalysis | None
    si_structure: Distribution
    si_residual: AsinhAnalysis | None

    def named_asinh_analyses(self) -> tuple[tuple[str, AsinhAnalysis | None], ...]:
        return (
            ("Structure", self.structure),
            ("Residual", self.residual),
            ("SI Residual", self.si_residual),
        )


@dataclass
class SampleStats:
    sample_count: int
    patch_means: PatchMeanAnalysis
    patch_ranges: Distribution
    range_percentiles: dict[str, float]
    components: PatchComponentAnalysis | None
    example_patches: tuple[tuple[str, torch.Tensor], ...] = ()


@dataclass
class LevelStats:
    z_level: int
    patch_size: int
    source: str
    dataset: PatchStats = field(default_factory=PatchStats)
    sample: SampleStats | None = None
    sin_cos: SinCosCalibration | None = None


@dataclass
class AnalysisResults:
    metadata: dict
    levels: list[LevelStats]
    physical_total: PatchStats
    z10_source: PatchStats | None


def fit_patch_mean_pdf(
    patch_means: torch.Tensor, *, grid_size: int = DEFAULT_GRID_SIZE,
) -> torch.Tensor:
    """Return a 2xN tensor containing a Gaussian-smoothed empirical PDF."""
    samples = patch_means.detach().flatten()
    sample_count = samples.numel()
    if not sample_count or grid_size < 2:
        raise ValueError("PDF fitting needs at least one sample and two grid points")
    stddev = samples.std(correction=0)
    bandwidth = torch.where(
        stddev > 0, stddev * sample_count ** (-0.2), torch.ones_like(stddev),
    )
    minimum, maximum = torch.aminmax(samples)
    minimum = minimum - 4.0 * bandwidth
    maximum = maximum + 4.0 * bandwidth
    grid_step = (maximum - minimum) / grid_size
    grid = minimum + (
        torch.arange(grid_size, device=samples.device, dtype=samples.dtype) + 0.5
    ) * grid_step
    bin_indices = ((samples - minimum) / grid_step).long().clamp(0, grid_size - 1)
    counts = torch.bincount(bin_indices, minlength=grid_size).to(samples.dtype)
    density = counts / (sample_count * grid_step)
    kernel_radius = max(1, int(torch.ceil(4.0 * bandwidth / grid_step).item()))
    kernel_positions = torch.arange(
        -kernel_radius, kernel_radius + 1, device=samples.device, dtype=samples.dtype,
    ) * grid_step
    kernel = torch.exp(-0.5 * (kernel_positions / bandwidth).square())
    kernel /= kernel.sum()
    density = F.conv1d(
        density.view(1, 1, -1), kernel.view(1, 1, -1), padding=kernel_radius,
    ).flatten()
    density /= density.sum() * grid_step
    return torch.stack((grid, density))


def evaluate_patch_pdf(pdf: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
    """Evaluate p(mean(patch)) for BCPP normalized-elevation patches."""
    return evaluate_patch_mean_pdf(pdf, patches.mean(dim=(-2, -1)))


def save_patch_mean_pdf(pdf: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pdf.cpu(), path)


def load_patch_mean_pdf(path: Path, *, device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.load(path, map_location=device, weights_only=True)


def _downsample_patches(patches: torch.Tensor) -> torch.Tensor:
    if patches.shape[-1] % 2:
        return patches.mean(dim=(2, 3), keepdim=True)
    return F.avg_pool2d(patches, 2)


def _update_patch_stats(
    stats: PatchStats, patches: torch.Tensor, original_patches: torch.Tensor, *,
    raw_patches: torch.Tensor | None = None,
    sin_cos_stats: SinCosStepStats | None = None,
) -> None:
    stats.patch_count += len(patches)
    stats.elevation_m.update(denormalize_elevation(patches) if raw_patches is None else raw_patches)
    stats.elevation.update(patches)
    stats.patch_means.update(patches.mean(dim=(1, 2, 3)))
    original_pixels = original_patches.flatten(1)
    stats.flat_patch_count += int((original_pixels.amax(1) == original_pixels.amin(1)).sum().item())
    stats.source_deviations.update(patches - patches.mean(dim=(1, 2, 3), keepdim=True))
    pooled = _downsample_patches(patches)
    stats.training_residuals.update(patches - F.interpolate(pooled, size=patches.shape[-2:], mode="nearest"))
    if sin_cos_stats is not None:
        sin_cos_stats.update(pooled - pooled.mean(dim=(-2, -1), keepdim=True))


@torch.inference_mode()
def analyze_patch_batches(
    batches: Iterable[torch.Tensor], *, z_level: int, patch_size: int,
) -> LevelStats:
    """Analyze normalized B1HW batches without fitting PDFs or writing artifacts."""
    if z_level not in ANALYSIS_Z_LEVELS:
        raise ValueError("Select z-levels between 0 and 10")
    stats = LevelStats(z_level, patch_size, "normalized batches")
    noise_std = NOISE_STD_M / load_elevation_normalization().std_m
    generator = None
    for patches in batches:
        if generator is None:
            generator = torch.Generator(device=patches.device).manual_seed(NOISE_SEED + z_level)
        noisy_patches = add_patch_noise(patches, stddev=noise_std, generator=generator)
        _update_patch_stats(stats.dataset, noisy_patches, patches)
    return stats


def _sample_distribution(values: torch.Tensor) -> Distribution:
    moments = Moments()
    moments.update(values)
    if moments.minimum == moments.maximum:
        radius = max(0.5, abs(moments.minimum) * 1e-6)
        edges = np.linspace(moments.minimum - radius, moments.maximum + radius, 257)
    else:
        edges = np.linspace(moments.minimum, moments.maximum, 257)
    histogram = Histogram.empty(edges)
    histogram.update(values)
    return Distribution(moments, histogram)


@torch.inference_mode()
def analyze_patch_means(
    patch_means: torch.Tensor, *, grid_size: int = DEFAULT_GRID_SIZE,
) -> PatchMeanAnalysis:
    """Fit already-normalized means; reusable for generated input-map crops."""
    if not patch_means.numel():
        raise ValueError("Patch-mean analysis needs at least one sample")
    return PatchMeanAnalysis(
        _sample_distribution(patch_means), fit_patch_mean_pdf(patch_means, grid_size=grid_size).cpu(),
    )


def _asinh_analysis(fit: AsinhFit | None) -> AsinhAnalysis | None:
    if fit is None:
        return None
    return AsinhAnalysis(fit, Histogram.empty(np.linspace(-fit.peak, fit.peak, 201)))


def _analyze_patch_components(patches: torch.Tensor) -> PatchComponentAnalysis:
    fits = fit_patch_asinh(patches)
    structure_analysis = _asinh_analysis(fits.structure)
    residual_analysis = _asinh_analysis(fits.residual)
    si_residual_analysis = _asinh_analysis(fits.si_residual)
    pooled_size = patches.shape[-2] // 2 * (patches.shape[-1] // 2)
    si_structure_peak = math.sqrt(pooled_size - 1)
    si_structure = Distribution.empty(np.linspace(-si_structure_peak, si_structure_peak, 201))
    for structure, residual in iter_patch_components(patches):
        pooled_std = pooled_patch_std(structure)
        si_structure.update(structure / pooled_std)
        for analysis, values in (
            (structure_analysis, structure),
            (residual_analysis, residual),
            (si_residual_analysis, residual / pooled_std),
        ):
            if analysis:
                fit = analysis.fit
                analysis.histogram.update(fit.transform(values).clamp(-fit.peak, fit.peak))
    return PatchComponentAnalysis(structure_analysis, residual_analysis, si_structure, si_residual_analysis)


def _analyze_sample(patches: torch.Tensor, z_level: int) -> SampleStats:
    means = analyze_patch_means(patches.mean(dim=(1, 2, 3)))
    ranges = patches.flatten(1).amax(1) - patches.flatten(1).amin(1)
    quantiles = torch.quantile(ranges, ranges.new_tensor((0.25, 0.5, 0.75, 0.9, 0.95, 0.99)))
    examples = []
    if z_level:
        lower_index = int((ranges - quantiles[0]).abs().argmin())
        upper_index = int((ranges - quantiles[2]).abs().argmin())
        examples.append(("Patch near P25 range", patches[lower_index:lower_index + 1].cpu().clone()))
        if upper_index != lower_index:
            examples.append(("Patch near P75 range", patches[upper_index:upper_index + 1].cpu().clone()))
    return SampleStats(
        len(patches), means, _sample_distribution(ranges),
        dict(zip(("50%", "75%", "90%", "95%", "99%"), quantiles[1:].tolist())),
        _analyze_patch_components(patches) if z_level else None,
        tuple(examples),
    )


@torch.inference_mode()
def analyze_patches(
    *, base_dir: Path = DEFAULT_ETOPO_BASE_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR,
    sample_size: int = DEFAULT_SAMPLE_SIZE, batch_size: int = DEFAULT_BATCH_SIZE,
    device: torch.device | str = "cuda", z_levels: Iterable[int] | None = None,
) -> AnalysisResults:
    """Scan ETOPO patch shards for levels z0 through z10."""
    if min(sample_size, batch_size) <= 0:
        raise ValueError("Sample sizes and batch size must be positive")
    base_dir, output_dir = Path(base_dir), Path(output_dir)
    device = torch.device(device)
    available = [z for z in ANALYSIS_Z_LEVELS if (base_dir / f"z{z}").is_dir()]
    selected = available if z_levels is None else sorted(set(z_levels))
    if not selected:
        raise FileNotFoundError(f"No z0–z10 patch datasets found in {base_dir}")
    if any(z not in ANALYSIS_Z_LEVELS for z in selected):
        raise ValueError("Select z-levels between 0 and 10")
    paths_by_level = {z: _discover_shards(base_dir, z, PATCH_SIZES[z]) for z in selected}
    omitted = [z for z in ANALYSIS_Z_LEVELS if z not in selected]
    print(f"Levels: {selected}; omitted physical levels: {omitted}", flush=True)
    levels = []
    physical_total = PatchStats()
    z10_source = None
    for z in selected:
        size = PATCH_SIZES[z]
        level = LevelStats(z, size, "physical shards")
        batches = iter_raw_patch_batches(paths_by_level[z], size, batch_size)
        generator = torch.Generator(device=device).manual_seed(NOISE_SEED + z)
        sin_cos_stats = SinCosStepStats(device) if z else None
        sample_batches = []
        sampled_count = 0
        print(f"Scanning z{z} ({size}x{size})...", flush=True)
        for batch_index, raw in enumerate(batches):
            raw = raw.to(device)
            noisy_raw = add_patch_noise(raw, stddev=NOISE_STD_M, generator=generator)
            patches = normalize_elevation(noisy_raw)
            if sampled_count < sample_size:
                sample = patches[:sample_size - sampled_count].cpu().clone()
                sample_batches.append(sample)
                sampled_count += len(sample)
            _update_patch_stats(level.dataset, patches, raw, raw_patches=noisy_raw, sin_cos_stats=sin_cos_stats)
            if (batch_index + 1) % 128 == 0:
                print(f"  scanned {level.dataset.patch_count:,} patches", flush=True)
        if not sampled_count:
            raise ValueError(f"No patches found for z{z}")
        physical_total.merge(level.dataset)
        if z == 10:
            z10_source = level.dataset
        sample = torch.cat(sample_batches).to(device)
        del sample_batches
        level.sample = _analyze_sample(sample, z)
        if sin_cos_stats is not None:
            level.sin_cos = sin_cos_stats.calibration()
        print(
            f"  z{z}: {level.dataset.patch_count:,} patches; "
            f"{level.dataset.flat_patch_count:,} flat; {level.sample.sample_count:,} fit samples",
            flush=True,
        )
        levels.append(level)
        del sample
    results = AnalysisResults({
        "base_dir": str(base_dir), "physical_levels": selected, "omitted_physical_levels": omitted,
        "device": str(device), "batch_size": batch_size,
        "sample_size_requested": sample_size,
        "fit_sampling": "first N patches in sorted shard order",
        "noise_std_m": NOISE_STD_M,
        "noise_seed": NOISE_SEED,
        "asinh_fitting": f"population std 1 with peak magnitude as close to {ASINH_TARGET_PEAK:g} as possible",
        "physical_total_population": "selected physical shards; pixel-weighted elevation and patch-weighted patch metrics",
        "source_deviations": "source - mean(source); all patches; mean over each source patch",
        "training_residuals": "target minus nearest-neighbor upsampled pooled target",
        "histogram_edge_policy": "out-of-range values accumulate in edge bins; counts recorded separately",
    }, levels, physical_total, z10_source)
    output_dir.mkdir(parents=True, exist_ok=True)
    for level in levels:
        save_patch_mean_pdf(level.sample.patch_means.pdf, output_dir / f"z{level.z_level}_patch_mean_pdf.pt")
    write_analysis_report(results, output_dir)
    return results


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


def _table_page(title: str, headers: list[str], rows: list[list[str]], notes: str):
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(15, 8.5))
    axis.axis("off")
    figure.text(0.035, 0.94, title, fontsize=19, weight="bold")
    figure.text(0.035, 0.86, notes, fontsize=9, va="top")
    first_column_width = max(
        1 / len(headers), min(0.32, max(len(row[0]) for row in [headers, *rows]) * 0.008),
    )
    other_column_width = (1 - first_column_width) / (len(headers) - 1)
    table = axis.table(
        cellText=rows, colLabels=headers, cellLoc="right", colLoc="right",
        colWidths=[first_column_width, *[other_column_width] * (len(headers) - 1)],
        bbox=[0, 0.06, 1, 0.7],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d5da")
        cell.set_facecolor("#e5eff1" if row == 0 else ("#f5f7f8" if row % 2 == 0 else "white"))
    return figure


def _draw_linear_histogram(axis, histogram: Histogram) -> None:
    percentages = 100 * histogram.counts / histogram.counts.sum()
    axis.stairs(percentages, histogram.edges, color="#206e82")
    axis.set_xlim(histogram.edges[0], histogram.edges[-1])
    axis.grid(alpha=0.2)


def _draw_asinh_chart(axis, analysis: AsinhAnalysis | None, *, component: str) -> None:
    axis.set(
        title=f"{component} asinh fit",
        xlabel="vs × asinh(vh × x)", ylabel="Observations per bin (%)",
    )
    if analysis is None:
        axis.text(0.5, 0.5, "No unit-std fit for a constant component", ha="center", transform=axis.transAxes)
        return
    _draw_linear_histogram(axis, analysis.histogram)
    fit = analysis.fit
    axis.set_title(f"{component} asinh fit\nvs = {fit.vs:.9g}, vh = {fit.vh:.9g}, peak = {fit.peak:.9g}")


def _draw_sin_cos_curve(axis, frequency: float | None) -> None:
    axis.set(title="High-frequency sin/cos", xlabel="Globally normalized elevation", ylabel="Feature value")
    if frequency is None:
        axis.text(0.5, 0.5, "No nonzero pooled steps", ha="center", transform=axis.transAxes)
        return
    heights = torch.linspace(-0.5 / frequency, 0.5 / frequency, 257, dtype=torch.float64)
    sine, cosine = apply_sin_cos_filters_at_frequencies(heights[None, None, :], (frequency,))[0]
    axis.plot(heights.numpy(), sine.numpy(), color="#206e82", label="sin")
    axis.plot(heights.numpy(), cosine.numpy(), color="#b34f43", label="cos")
    axis.set_title(f"High-frequency sin/cos\n{frequency:.6g} cycles per normalized elevation unit", fontsize=10)
    axis.set_ylim(-1.05, 1.05)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.2)


def _draw_sin_cos_example(axes, label: str, patch: torch.Tensor, frequency: float) -> None:
    pooled = _downsample_patches(patch)
    sine, cosine = apply_sin_cos_filters_at_frequencies(pooled, (frequency,))[0]
    minimum, maximum = (value.item() for value in torch.aminmax(patch))
    panels = (
        (label, patch[0, 0], "terrain", minimum, maximum),
        ("2×2 average pool", pooled[0, 0], "terrain", minimum, maximum),
        ("High-frequency sine", sine, "coolwarm", -1, 1),
        ("High-frequency cosine", cosine, "coolwarm", -1, 1),
    )
    for index, (axis, (title, values, cmap, low, high)) in enumerate(zip(axes, panels)):
        image = axis.imshow(values.numpy(), cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        axis.set(title=title, xticks=[], yticks=[])
        if index in (1, 3):
            colorbar = axis.figure.colorbar(image, cax=axis.inset_axes([1.035, 0.1, 0.04, 0.8]))
            colorbar.ax.tick_params(labelsize=8)


def write_level_charts(level: LevelStats):
    """Draw the per-level distributions and component histograms."""
    plt = _pyplot()
    stats, sample = level.dataset, level.sample
    charts = [
        (stats.elevation, "Target elevations (full scan)", "Normalized elevation"),
        (sample.patch_means.distribution, "Target patch means (sampled)", "Mean normalized elevation"),
        (stats.source_deviations, "Source minus source patch mean (full scan)", "Normalized elevation deviation"),
        (sample.patch_ranges, "Target patch ranges (sampled)", "max(patch) - min(patch)"),
    ]
    if level.z_level:
        charts.append((stats.training_residuals, "Training residuals (full scan)", "Target minus nearest parent"))
    components = sample.components
    panel_count = 2 * len(charts) + (4 if components else 0)
    frequency = level.sin_cos.high_frequency if level.sin_cos else None
    examples = sample.example_patches if frequency is not None else ()
    distribution_rows = math.ceil((panel_count + int(level.sin_cos is not None)) / 4)
    rows = distribution_rows + len(examples)
    figure, axes = plt.subplots(rows, 4, figsize=(24, 4 * rows), squeeze=False)
    for index, (distribution, title, xlabel) in enumerate(charts):
        is_mean = distribution is sample.patch_means.distribution
        is_range = distribution is sample.patch_ranges
        for log_scale in (False, True):
            axis = axes.flat[2 * index + int(log_scale)]
            _draw_distribution(axis, distribution, label="Observed",
                               percent=not (is_mean or is_range),
                               log_scale=log_scale, positive=is_range)
            _set_distribution_scale(axis, distribution, ("log" if is_range else "symlog") if log_scale else "linear")
            if is_mean:
                grid, density = sample.patch_means.pdf.numpy()
                axis.plot(grid, np.where(density > 0, density, np.nan) if log_scale else density,
                          color="#b34f43", label="Smoothed PDF")
                low, high = axis.get_xlim()
                axis.set_xlim(min(low, grid[0]), max(high, grid[-1]))
            elif is_range:
                for percentile, value in sample.range_percentiles.items():
                    if not log_scale or value > 0:
                        axis.axvline(value, linestyle=":", label=f"{percentile}: {value:.4g}")
            axis.set_title(title + (" — log" if log_scale else " — linear"), fontsize=10)
            axis.set_xlabel(xlabel)
            if distribution.moments.count:
                axis.legend(fontsize=7)
    if components:
        start = 2 * len(charts)
        for offset, (component, analysis) in zip((0, 1, 3), components.named_asinh_analyses()):
            _draw_asinh_chart(axes.flat[start + offset], analysis, component=component)
        si_axis = axes.flat[start + 2]
        si_structure = components.si_structure
        bounds = si_structure.moments
        si_axis.set(
            title=f"SI Structure\nmin = {_format(bounds.minimum)}, max = {_format(bounds.maximum)}",
            xlabel="Centered pooled elevation / pooled std",
            ylabel="Observations per bin (%)",
        )
        _draw_linear_histogram(si_axis, si_structure.histogram)
    if level.sin_cos is not None:
        _draw_sin_cos_curve(axes.flat[panel_count], frequency)
        panel_count += 1
    for axis in axes.flat[panel_count:distribution_rows * 4]:
        axis.set_visible(False)
    for axis in axes.flat[:panel_count]:
        axis.tick_params(labelsize=8)
    for example_axes, (label, patch) in zip(axes[distribution_rows:], examples):
        _draw_sin_cos_example(example_axes, label, patch, frequency)
    figure.suptitle(
        f"z{level.z_level}: {level.patch_size}x{level.patch_size} with {stats.patch_count:,} patches "
        f"({stats.flat_patch_count:,} flat before noise).\n"
        "Full-scan edge bins include out-of-range values. "
        "Log views omit empty frequency bins and use symlog for signed axes.", fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def write_analysis_report(results: AnalysisResults, output_dir: Path) -> None:
    """Write exactly one chart PNG per selected level and a PDF containing those pages."""
    from matplotlib.backends.backend_pdf import PdfPages
    plt = _pyplot()
    output_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_dir / "patch_analysis.pdf") as pdf:
        def save(figure, name):
            pdf.savefig(figure)
            plt.close(figure)

        summaries = [("physical_dataset", "Pooled physical z0-z10", results.physical_total)]
        if results.z10_source is not None:
            summaries.append(("z10_source_dataset", "z10 source dataset (full scan)", results.z10_source))
        rows = []
        for _, label, stats in summaries:
            for units, moments in (("meters", stats.elevation_m), ("normalized", stats.elevation.moments)):
                rows.append([label, units, f"{stats.patch_count:,}", f"{moments.count:,}", *[
                    _format(value) for value in (moments.minimum, moments.mean, moments.maximum)
                ]])
        metadata = results.metadata
        notes = (
            f"Source: {metadata['base_dir']}\n"
            f"Physical levels: {metadata['physical_levels']}; omitted: {metadata['omitted_physical_levels']}. "
            f"Fit sample limit is the first {metadata['sample_size_requested']:,} patches.\n"
            "Analysis adds independent Gaussian noise with a standard deviation of 1 mm per pixel. "
            "Flat counts come from the original patches."
        )
        save(_table_page("Whole-dataset elevation statistics", [
            "Population", "Units", "Patches", "Pixels / samples", "Min", "Mean", "Max",
        ], rows, notes), "dataset_summary")
        for name, label, stats in summaries:
            metrics = (
                ("elevation", "Elevation (pixels)"), ("patch_means", "Patch means (all patches)"),
                ("source_deviations", "Source minus patch mean (all patches)"),
                ("training_residuals", "Training residuals (all patches)"),
            )
            rows = []
            for attr, title in metrics:
                moments = getattr(stats, attr).moments
                rows.append([title, f"{moments.count:,}", *[_format(value) for value in (
                    moments.minimum, moments.mean, moments.maximum,
                )]])
            save(_table_page(f"{label}: full population statistics", [
                "Metric (normalized elevation)", "Observations", "Min", "Mean", "Max",
            ], rows, f"Patches: {stats.patch_count:,}; flat: {stats.flat_patch_count:,}. "
                "Each metric is weighted by its observation count.\n"
                "Source deviation = source - mean(source); Train = target - upsample(pool(source))."),
                 f"{name}_metrics")
        levels = results.levels
        for start in range(0, len(levels), 11):
            group = levels[start:start + 11]
            labels = [f"z{level.z_level}" for level in group]
            for units, attr in (("normalized elevation", "elevation"), ("meters", "elevation_m")):
                rows = []
                for label, level in zip(labels, group):
                    metric = getattr(level.dataset, attr)
                    moments = metric.moments if isinstance(metric, Distribution) else metric
                    rows.append([label, f"{level.patch_size}x{level.patch_size}", f"{level.dataset.patch_count:,}",
                                 f"{level.dataset.flat_patch_count:,}", *[_format(value) for value in (
                                     moments.minimum, moments.mean, moments.maximum,
                                 )]])
                save(_table_page(f"Per-level elevation statistics ({units})", [
                    "Level", "Patch", "Patches", "Flat", "Min", "Mean", "Max",
                ], rows, "The scans include flat patches."),
                     f"level_elevation_{attr}_{start}")
            asinh_rows = []
            for label, level in zip(labels, group):
                sample = level.sample
                if sample.components:
                    for name, analysis in sample.components.named_asinh_analyses():
                        fit = analysis.fit if analysis else None
                        peak = f"{fit.peak:.9g}" if fit else "N/A"
                        asinh_rows.append([
                            label, name, f"{sample.sample_count:,}",
                            *([f"{fit.vs:.9g}", f"{fit.vh:.9g}", _format(fit.stddev)] if fit else ["N/A"] * 3),
                            peak,
                        ])
            for offset in range(0, len(asinh_rows), 20):
                save(_table_page("Asinh scale fits", [
                    "Level", "Component", "Fit patches", "vs", "vh", "Transformed std", "Peak magnitude",
                ], asinh_rows[offset:offset + 20],
                    f"The fit keeps a population standard deviation of 1 and aims for a peak of {ASINH_TARGET_PEAK:g}.\n"
                    "SI residuals divide by the std of the 2×2-pooled patch before fitting."),
                     f"asinh_{start + offset}")
        for level in results.levels:
            figure = write_level_charts(level)
            pdf.savefig(figure)
            figure.savefig(output_dir / f"z{level.z_level}_analysis.png", dpi=120)
            plt.close(figure)
    # Remove only the obsolete report files this script used to own.
    obsolete = ["dataset_summary.png", "trends_log.png", "trends_linear.png", "patch_std_comparison_log.png"]
    for population in ("physical_dataset", "z10_source_dataset"):
        obsolete += [f"{population}_{kind}.png" for kind in ("metrics", "histograms", "downsampling")]
    for start in (0, 11):
        obsolete += [f"{kind}_{start}.png" for kind in (
            "level_elevation_elevation", "level_elevation_elevation_m", "level_variability", "level_downsampling", "calibration",
        )]
    for index in (0, 1):
        obsolete += [f"dataset_{kind}_{index}.png" for kind in ("metrics", "histograms")]
    for level in results.levels:
        obsolete += [f"z{level.z_level}_{kind}.png" for kind in (
            "downsampling", "patch_mean_histogram", "patch_value_range_histogram", "upscale_delta_histogram",
            "nonflat_patch_stds_histogram", "reconstruction_residuals_histogram", "training_residuals_histogram",
        )]
    for name in obsolete:
        (output_dir / name).unlink(missing_ok=True)
    print(f"Wrote {output_dir / 'patch_analysis.pdf'} and one PNG per z-level", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_ETOPO_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--z-levels", type=int, nargs="+", choices=ANALYSIS_Z_LEVELS)
    analyze_patches(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
