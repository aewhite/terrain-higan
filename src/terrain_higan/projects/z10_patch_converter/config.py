"""Training settings for independent real-z10 converters."""
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR
from terrain_higan.projects.z10_patch_converter.calculate_stats import DEFAULT_OUTPUT


@dataclass
class PatchConverterConfig:
    device: str = "cuda:0"
    z_levels: tuple[int, ...] = tuple(range(11, 21))
    num_steps: int = 50_000
    patches_per_batch: int = 1024
    candidates_per_batch: int = 16384
    learning_rate: float = 1e-4
    difference_weight: float = 0.01
    max_grad_norm: float = 1.0
    central_fraction: float = 0.95
    cap_stddevs: float = 5.0
    calibration_candidates: int = 2_000_000
    calibration_selected: int = 125_000
    recalculate_stats: bool = True
    log_every_steps: int = 100
    image_every_steps: int = 1000
    checkpoint_every_steps: int = 5000
    seed: int = 42
    base_dir: Path = DEFAULT_ETOPO_BASE_DIR
    analysis_dir: Path = DEFAULT_DATA_DIR / "stats"
    stats_path: Path = DEFAULT_OUTPUT
    model_dir: Path = DEFAULT_MODELS_DIR / "z10_patch_converter"
    run_root: Path = DEFAULT_RUNS_DIR / "z10_patch_converter"
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    resume: Path | None = None

    def __post_init__(self):
        self.z_levels = tuple(self.z_levels)
        if not self.z_levels or len(set(self.z_levels)) != len(self.z_levels):
            raise ValueError("Select unique target zoom levels")
        if any(z not in range(11, 21) for z in self.z_levels):
            raise ValueError("Target zooms must be z11 through z20")
        if min(self.num_steps, self.patches_per_batch, self.candidates_per_batch,
               self.calibration_candidates, self.calibration_selected, self.log_every_steps,
               self.image_every_steps, self.checkpoint_every_steps) <= 0:
            raise ValueError("Counts and intervals must be positive")
        if self.candidates_per_batch < self.patches_per_batch:
            raise ValueError("Need at least as many candidates as selected patches")
        if self.calibration_selected > self.calibration_candidates:
            raise ValueError("Calibration selection exceeds candidate count")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if not 0 < self.central_fraction <= 1:
            raise ValueError("central_fraction must be in (0, 1]")
        for value in (self.difference_weight, self.cap_stddevs):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Loss weight and PDF cap must be finite and nonnegative")
        if self.resume is not None and len(self.z_levels) != 1:
            raise ValueError("Resume selects exactly one target and uses its saved calibration")
