"""Disk-backed training calibration, with no dependency on PyTorch."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from terrain_higan.paths import DEFAULT_DATA_DIR

DEFAULT_STATS_DIR = DEFAULT_DATA_DIR / "stats"
BUNDLED_STATS_DIR = Path(__file__).parent / "inference" / "stats"


@dataclass(frozen=True)
class TerrainStats:
    """Observed meter moments; bounds and divisors use the shared z0 units."""

    z_level: int
    elevation_mean_m: float
    elevation_std_m: float
    residual_divisor: float
    patch_deviation_divisor: float
    dataset_sample_count: int
    dataset_minimum_value: float
    dataset_maximum_value: float
    dataset_minimum_raw_residual: float
    dataset_maximum_raw_residual: float
    dataset_minimum_patch_deviation: float
    dataset_maximum_patch_deviation: float


@lru_cache(maxsize=21)
def load_dataset_stats(z_level: int) -> TerrainStats:
    if not 0 <= z_level <= 20:
        raise ValueError("z_level must be in 0..20")
    root = BUNDLED_STATS_DIR if BUNDLED_STATS_DIR.is_dir() else DEFAULT_STATS_DIR
    path = root / f"z{z_level}" / "stats.json"
    try:
        document = json.loads(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Missing {path}; run python -m terrain_higan.etopo.generate_dataset_stats {z_level}"
        ) from None
    if document["format_version"] != 3:
        raise ValueError(f"Regenerate dataset stats for z{z_level} with stats-derived clipping bounds")
    return TerrainStats(**document["stats"])


class _TerrainStats:
    def __len__(self):
        return 21

    def __getitem__(self, z_level):
        return load_dataset_stats(z_level)

    def __iter__(self):
        return (self[z] for z in range(len(self)))


TERRAIN_STATS = _TerrainStats()


@dataclass(frozen=True)
class ElevationNormalization:
    """Shared elevation units, measured from the z0 dataset."""

    mean_m: float
    std_m: float


def load_elevation_normalization() -> ElevationNormalization:
    stats = TERRAIN_STATS[0]
    return ElevationNormalization(stats.elevation_mean_m, stats.elevation_std_m)


def load_dct_log_magnitude_shift(stats_dir: Path | None = None) -> list[list[float]]:
    """Synthetic targets share the shift computed by the z11 stats call."""
    path = (DEFAULT_STATS_DIR if stats_dir is None else stats_dir) / "z11" / "stats.json"
    try:
        shift = json.loads(path.read_text())["dct_log_magnitude_shift"]
    except (FileNotFoundError, KeyError):
        raise ValueError(
            f"Missing DCT shift in {path}; run python -m terrain_higan.etopo.generate_dataset_stats 11 first"
        ) from None
    if len(shift) != 10 or any(len(row) != 10 for row in shift):
        raise ValueError(f"DCT shift in {path} must be a 10x10 matrix")
    return shift
