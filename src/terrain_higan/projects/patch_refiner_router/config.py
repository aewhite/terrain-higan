"""Training settings and artifact paths for the patch refiner router."""

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from terrain_higan.paths import (
    DEFAULT_DATA_DIR, DEFAULT_FABDEM_BASE_DIR, DEFAULT_FABDEM_STATS_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR,
)
from terrain_higan.projects.zn_map_upscaler.config import Z_LEVEL_CONFIGS


ZOOM_LEVELS = range(11, 15)
CALIBRATION_Z_LEVEL = 11
PARENT_SIZE = 5


@dataclass(frozen=True)
class PatchRefinerRouterConfig:
    z_level: int = 11
    device: str = "cuda:0"
    num_steps: int = 10_000
    patches_per_class: int = 512
    loading_workers: int = 2
    prefetch_factor: int = 2
    validation_patches_per_class: int = 2048
    validation_fraction: float = 0.1
    learning_rate: float = 1e-3
    log_every_steps: int = 100
    validation_every_steps: int = 500
    seed: int = 20261205
    base_dir: Path = DEFAULT_FABDEM_BASE_DIR
    maps_dir: Path = DEFAULT_DATA_DIR / "maps"
    calibration_dir: Path = DEFAULT_FABDEM_STATS_DIR
    model_dir: Path = DEFAULT_MODELS_DIR / "patch_refiner_router"
    run_root: Path = DEFAULT_RUNS_DIR / "patch_refiner_router"
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S_%f"))

    def __post_init__(self):
        if self.z_level not in ZOOM_LEVELS:
            raise ValueError("Router zoom must be between 11 and 14")
        for name in ("num_steps", "patches_per_class", "prefetch_factor", "validation_patches_per_class",
                     "log_every_steps", "validation_every_steps"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.loading_workers < 0:
            raise ValueError("loading_workers must be nonnegative")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not self.run_name or Path(self.run_name).name != self.run_name or self.run_name in (".", ".."):
            raise ValueError("run_name must be a single directory name")

    @property
    def predecessor_dir(self):
        return self.maps_dir / Z_LEVEL_CONFIGS[self.z_level - 2].level_name

    @property
    def model_level_dir(self):
        return self.model_dir / f"z{self.z_level}"

    @property
    def model_run_dir(self):
        return self.model_level_dir / self.run_name

    @property
    def run_dir(self):
        return self.run_root / f"z{self.z_level}" / self.run_name
