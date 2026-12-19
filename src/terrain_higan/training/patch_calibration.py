"""Fit and persist shared patch calibration for training."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F

from terrain_higan.dataset_stats import DEFAULT_STATS_DIR, load_elevation_normalization
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR, _discover_shards, iter_raw_patch_batches
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.etopo.patch_mean_pdf import fit_patch_mean_pdf, save_patch_mean_pdf
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.paths import DEFAULT_FABDEM_BASE_DIR, DEFAULT_FABDEM_STATS_DIR

CALIBRATION_Z_LEVELS = range(1, 15)
DEFAULT_SAMPLE_SIZE = 2_000_000
DEFAULT_BATCH_SIZE = 16_384
CARDINAL_SAMPLE_SIZE = 32_768
NOISE_STD_M = 0.001
NOISE_SEED = 0
COMPONENT_CHUNK_VALUES = 4_194_304
ASINH_TARGET_STD = 1.0
ASINH_TARGET_PEAK = 5.0
ASINH_PEAK_TOLERANCE = 1e-6
CALIBRATION_FORMAT_VERSION = 4


@dataclass(frozen=True)
class AsinhFit:
    vs: float
    vh: float
    stddev: float
    peak: float

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        return self.vs * torch.asinh(self.vh * values)


@dataclass(frozen=True)
class ValueRange:
    minimum: float
    maximum: float


@dataclass(frozen=True)
class PatchValueRanges:
    elevation: ValueRange
    residual: ValueRange


@dataclass(frozen=True)
class PatchCalibration:
    z_level: int
    patch_size: int
    sample_count: int
    batch_size: int
    noise_std_m: float
    noise_seed: int
    residual_asinh_fit: AsinhFit
    range_patch_count: int
    ranges: PatchValueRanges
    residual_geometric_mean: float
    cardinal_difference_asinh_divisor: float
    critic_difference_asinh_divisor: float


def add_patch_noise(
    patches: torch.Tensor, *, stddev: float, generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add independent Gaussian noise in the input tensor's elevation units."""
    noise = torch.randn(patches.shape, device=patches.device, dtype=torch.float64, generator=generator)
    return torch.add(patches, noise, alpha=stddev)


def patch_residual(patches: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
    """Subtract the nearest-upsampled 2x2 patch means."""
    return patches - F.interpolate(pooled, scale_factor=2, mode="nearest")


def iter_patch_fit_chunks(patches: torch.Tensor) -> Iterator[torch.Tensor]:
    chunk_size = max(1, COMPONENT_CHUNK_VALUES // patches[0].numel())
    for batch in patches.split(chunk_size):
        yield batch.double()


def fit_asinh(chunks: list[torch.Tensor]) -> AsinhFit | None:
    """Fit unit population std with a peak as close to the target as possible."""
    chunks = [values.double() for values in chunks]
    maximum = torch.stack([values.abs().amax() for values in chunks]).amax().item()
    if maximum == 0:
        return None
    count = sum(values.numel() for values in chunks)

    def evaluate(log_gain: float) -> tuple[float, float, float]:
        gain = math.exp(log_gain)
        vh = gain / maximum
        vs = 1 / math.asinh(vh * maximum)
        totals = chunks[0].new_zeros(2)
        for values in chunks:
            transformed = vs * torch.asinh(vh * values)
            totals += torch.stack((transformed.sum(), transformed.square().sum()))
        total, squared_total = totals.tolist()
        variance = squared_total / count - (total / count) ** 2
        return vs, vh, math.sqrt(max(0.0, variance))

    def select_gain() -> tuple[float, float, float]:
        # The trial transform has peak 1. After standardizing to unit std,
        # its peak is the reciprocal of the measured trial std.
        def error(fit: tuple[float, float, float]) -> float:
            return ASINH_TARGET_STD / fit[2] - ASINH_TARGET_PEAK if fit[2] else math.inf

        initial = evaluate(0.0)  # vh * maximum == 1 gives mild compression.
        initial_error = error(initial)
        if initial[2] == 0 or abs(initial_error) <= ASINH_PEAK_TOLERANCE:
            return initial

        log_float64_limit = math.log(torch.finfo(torch.float64).max / 2)
        upper_limit = min(log_float64_limit, log_float64_limit + math.log(maximum))
        increasing = [step for step in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if step < upper_limit]
        increasing.append(upper_limit)
        decreasing = (-1, -2, -4, -8, -16)
        directions = (increasing, decreasing) if initial_error > 0 else (decreasing, increasing)
        candidates = {0.0: initial}
        for steps in directions:
            previous_log, previous_error = 0.0, initial_error
            for log_gain in steps:
                candidate = evaluate(log_gain)
                candidates[log_gain] = candidate
                candidate_error = error(candidate)
                if abs(candidate_error) <= ASINH_PEAK_TOLERANCE:
                    return candidate
                if candidate_error * previous_error < 0:
                    for _ in range(32):
                        midpoint = (previous_log + log_gain) / 2
                        candidate = evaluate(midpoint)
                        candidate_error = error(candidate)
                        if abs(candidate_error) <= ASINH_PEAK_TOLERANCE:
                            break
                        if candidate_error * previous_error > 0:
                            previous_log, previous_error = midpoint, candidate_error
                        else:
                            log_gain = midpoint
                    return candidate
                previous_log, previous_error = log_gain, candidate_error

        # No crossing was bracketed. Refine the closest interior candidate.
        # An endpoint also covers an optimum in the nearly linear regime.
        sampled_gains = sorted(candidates)
        best_log = min(sampled_gains, key=lambda gain: abs(error(candidates[gain])))
        best_error = abs(error(candidates[best_log]))
        index = sampled_gains.index(best_log)
        if 0 < index < len(sampled_gains) - 1:
            lower, upper = sampled_gains[index - 1], sampled_gains[index + 1]
            for _ in range(20):
                left = lower + (upper - lower) / 3
                right = upper - (upper - lower) / 3
                for gain in (left, right):
                    candidates[gain] = evaluate(gain)
                left_error, right_error = (abs(error(candidates[gain])) for gain in (left, right))
                best_error = min(best_error, left_error, right_error)
                if left_error < right_error:
                    upper = right
                else:
                    lower = left

        # Among practically tied fits, prefer the gain closest to mild compression.
        tied = (gain for gain, fit in candidates.items()
                if abs(error(fit)) <= best_error + ASINH_PEAK_TOLERANCE)
        return candidates[min(tied, key=abs)]

    vs, vh, stddev = select_gain()
    if stddev == 0:
        return None
    correction = ASINH_TARGET_STD / stddev
    vs *= correction
    peak = vs * math.asinh(vh * maximum)
    return AsinhFit(vs, vh, stddev * correction, peak)


def save_patch_calibration(calibration: PatchCalibration, *, stats_dir: Path = DEFAULT_STATS_DIR) -> Path:
    path = Path(stats_dir) / f"z{calibration.z_level}" / "calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"format_version": CALIBRATION_FORMAT_VERSION, **asdict(calibration)},
                         indent=2, allow_nan=False)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp_path = Path(file.name)
        try:
            file.write(payload + "\n")
            file.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return path


def load_patch_calibration(z_level: int, *, stats_dir: Path = DEFAULT_STATS_DIR) -> PatchCalibration:
    """Read saved calibration for this zoom without opening any dataset shards."""
    path = Path(stats_dir) / f"z{z_level}" / "calibration.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.pop("format_version", None) != CALIBRATION_FORMAT_VERSION or document.get("z_level") != z_level:
        raise ValueError(f"Unexpected calibration format or zoom level in {path}. Regenerate calibration for z{z_level}.")
    document["residual_asinh_fit"] = AsinhFit(**document["residual_asinh_fit"])
    document["ranges"] = PatchValueRanges(**{
        name: ValueRange(**bounds) for name, bounds in document["ranges"].items()
    })
    return PatchCalibration(**document)


def bilinear_cardinal_steps(parent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return differences along each unique edge between valid bilinear samples."""
    # Interpolate relative elevations so a constant patch stays exactly zero.
    parent = parent - parent[..., :1, :1]
    fine = F.interpolate(parent, scale_factor=2, mode="bilinear", align_corners=False)[..., 1:-1, 1:-1]
    return fine[..., 1:] - fine[..., :-1], fine[..., 1:, :] - fine[..., :-1, :]


def cardinal_edge_magnitudes(patches: torch.Tensor, elevation_scale: float) -> torch.Tensor:
    """Read each valid bilinear edge once, in z0-normalized elevation units."""
    return _parent_cardinal_magnitudes(F.avg_pool2d(patches.double(), 2), elevation_scale)


def _parent_cardinal_magnitudes(parents: torch.Tensor, elevation_scale: float) -> torch.Tensor:
    dx, dy = bilinear_cardinal_steps(parents)
    return torch.cat((dx.flatten(), dy.flatten())).abs_().div_(elevation_scale)


def fit_cardinal_asinh_divisor(magnitudes: torch.Tensor) -> float | None:
    """Fit unit population std for signed pairs, including zero edges."""
    nonzero = magnitudes[magnitudes > 0]
    if not nonzero.numel():
        return None

    nonzero_fraction = nonzero.numel() / magnitudes.numel()
    # Keep the divisor usable by the float32 feature transform for very sparse samples.
    minimum = math.log(torch.finfo(torch.float32).tiny) / 2
    low = (nonzero.min().log() - 1 / math.sqrt(nonzero_fraction)).clamp_min(minimum)
    high = torch.maximum(nonzero.max().log(), low)
    for _ in range(40):
        middle = (low + high) / 2
        transformed = (nonzero / middle.exp()).asinh()
        above = transformed.square().mean() * nonzero_fraction > 1
        low = torch.where(above, middle, low)
        high = torch.where(above, high, middle)
    return ((low + high) / 2).exp().item()


def fit_critic_difference_asinh_divisor(patches: torch.Tensor, elevation_scale: float = 1.0) -> float:
    """Fit signed target-grid differences, including the zeros from replicate padding."""
    height, width = patches.shape[-2:]
    # Each interior edge gives a signed pair. Two zero channels along opposing
    # edges give one zero pair per row or column.
    magnitudes = torch.cat((
        patches.diff(dim=-1).flatten(),
        patches.diff(dim=-2).flatten(),
        patches.new_zeros(len(patches) * (height + width)),
    )).abs_().div_(elevation_scale)
    divisor = fit_cardinal_asinh_divisor(magnitudes)
    if divisor is None:
        raise ValueError("No nonzero target-grid differences found for critic calibration")
    return divisor


@torch.inference_mode()
def generate_patch_calibration(
    z_level: int, *, base_dir: Path | None = None, stats_dir: Path | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE, batch_size: int = DEFAULT_BATCH_SIZE,
    device: torch.device | str = "cuda",
    normalized_batches: Iterable[torch.Tensor | tuple[torch.Tensor, torch.Tensor]] | None = None,
    save_mean_pdf: bool = False,
    elevation_bounds: ValueRange | None = None,
) -> Path:
    """Fit patch statistics, optionally using separately measured elevation extrema."""
    if normalized_batches is None and z_level not in CALIBRATION_Z_LEVELS:
        raise ValueError("Select a calibration zoom from z1 through z14 for physical shards")
    fabdem = normalized_batches is None and z_level >= 11
    if base_dir is None:
        base_dir = DEFAULT_FABDEM_BASE_DIR if fabdem else DEFAULT_ETOPO_BASE_DIR
    if stats_dir is None:
        stats_dir = DEFAULT_FABDEM_STATS_DIR if fabdem else DEFAULT_STATS_DIR
    if min(sample_size, batch_size) <= 0:
        raise ValueError("Sample size and batch size must be positive")
    patch_size = PATCH_SIZES[z_level]
    device = torch.device(device)
    noise_seed = NOISE_SEED + z_level
    from_shards = normalized_batches is None
    if from_shards:
        paths = _discover_shards(base_dir, z_level, patch_size)
        generator = torch.Generator(device=device).manual_seed(noise_seed)
        noise_std_m = NOISE_STD_M
        batches = iter_raw_patch_batches(paths, patch_size, batch_size)
        cardinal_unit = load_elevation_normalization().std_m
    else:
        noise_std_m = 0.0
        batches = normalized_batches
        cardinal_unit = 1.0
    samples = []
    remaining = sample_size
    cardinal_samples = []
    critic_samples = []
    cardinal_remaining = min(sample_size, CARDINAL_SAMPLE_SIZE)
    range_patch_count = 0
    minimums = torch.full((2,), math.inf, device=device, dtype=torch.float64)
    maximums = torch.full_like(minimums, -math.inf)
    residual_log_sum = torch.zeros((), device=device, dtype=torch.float64)
    residual_count = torch.zeros((), device=device, dtype=torch.int64)
    for reference in batches:
        parents = None
        if isinstance(reference, tuple):
            reference, parents = reference
        patches = reference.to(device=device, dtype=torch.float64)
        if cardinal_remaining:
            targets = patches[:cardinal_remaining]
            critic_samples.append(targets.to(device="cpu", copy=True))
            pooled = F.avg_pool2d(targets, 2) if parents is None else parents[:cardinal_remaining]
            sample = pooled.to(device="cpu", dtype=torch.float64, copy=True)
            cardinal_samples.append(sample)
            cardinal_remaining -= len(sample)
        if from_shards:
            patches = normalize_elevation(add_patch_noise(patches, stddev=noise_std_m, generator=generator))
        residual = patch_residual(patches, F.avg_pool2d(patches, 2))
        batch_minimums, batch_maximums = zip(torch.aminmax(patches), torch.aminmax(residual))
        minimums = torch.minimum(minimums, torch.stack(batch_minimums))
        maximums = torch.maximum(maximums, torch.stack(batch_maximums))
        magnitudes = residual.abs()
        nonzero = magnitudes > 0
        residual_log_sum += magnitudes.masked_fill_(~nonzero, 1).log_().sum()
        residual_count += nonzero.sum()
        range_patch_count += len(patches)
        if remaining:
            sample = patches[:remaining].cpu().clone()
            samples.append(sample)
            remaining -= len(sample)
    if not samples:
        raise ValueError(f"No patches found for z{z_level}")
    nonzero_count = residual_count.item()
    if not nonzero_count:
        raise ValueError(f"No nonzero residuals found for z{z_level}")
    patches = torch.cat(samples)
    del samples
    magnitudes = _parent_cardinal_magnitudes(torch.cat(cardinal_samples).to(device), cardinal_unit)
    cardinal_divisor = fit_cardinal_asinh_divisor(magnitudes)
    del cardinal_samples, magnitudes
    if cardinal_divisor is None:
        raise ValueError(f"No nonzero parent-grid differences found for z{z_level} calibration")
    critic_divisor = fit_critic_difference_asinh_divisor(torch.cat(critic_samples).to(device), cardinal_unit)
    del critic_samples
    elevation, residual_bounds = (
        ValueRange(low, high) for low, high in zip(minimums.tolist(), maximums.tolist())
    )
    ranges = PatchValueRanges(elevation_bounds if elevation_bounds is not None else elevation, residual_bounds)
    residual_asinh_fit = fit_asinh([
        patch_residual(batch, F.avg_pool2d(batch, 2))
        for batch in iter_patch_fit_chunks(patches.to(device))
    ])
    if residual_asinh_fit is None:
        raise ValueError(f"Missing residual asinh fit for z{z_level}")
    calibration = PatchCalibration(
        z_level=z_level, patch_size=patch_size, sample_count=len(patches), batch_size=batch_size,
        noise_std_m=noise_std_m, noise_seed=noise_seed, residual_asinh_fit=residual_asinh_fit,
        range_patch_count=range_patch_count, ranges=ranges,
        residual_geometric_mean=math.exp(residual_log_sum.item() / nonzero_count),
        cardinal_difference_asinh_divisor=cardinal_divisor,
        critic_difference_asinh_divisor=critic_divisor,
    )
    if save_mean_pdf:
        pdf = fit_patch_mean_pdf(patches.mean(dim=(1, 2, 3)))
        save_patch_mean_pdf(pdf, Path(stats_dir) / f"z{z_level}" / "patch_mean_pdf.pt")
    return save_patch_calibration(calibration, stats_dir=stats_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("z_level", type=int, choices=CALIBRATION_Z_LEVELS)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--stats-dir", type=Path)
    parser.add_argument("--save-mean-pdf", action="store_true", help="Save the sampling PDF from the fit sample")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE,
                        help="Cap the asinh fit samples. Bounds and residual scale use all patches.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="cuda")
    path = generate_patch_calibration(**vars(parser.parse_args()))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
