"""Per-level training and artifact settings."""
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path

from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR


@dataclass(frozen=True)
class HighZoomConfig:
    z_level: int = 11
    device: str = "cuda:0"
    predecessor_dir: Path | None = None
    source_map_size: int = 32
    refiner_path: Path = DEFAULT_MODELS_DIR / "stochastic_patch_refiner/z10/latest/generator.pt"
    patches_per_batch: int = 256
    candidates_per_batch: int = 4096
    calibration_samples: int = 16384
    num_steps: int = 50000
    learning_rate: float = 1e-4
    coarse_loss_weight: float = 1.0
    hyperplane_loss_weight: float = 1.0
    fine_hyperplane_loss_weight: float = 1.0
    detail_loss_weight: float = 1.0
    mean_loss_weight: float = 1.0
    raw_std_loss_weight: float = 1.0
    critic_center_loss_weight: float = 0.001
    critic_l1_loss_weight: float = 1e-5
    central_fraction: float = 0.95
    cap_stddevs: float = 5.0
    log_every_steps: int = 100
    image_every_steps: int = 2500
    checkpoint_every_steps: int = 5000
    preview_count: int = 8
    seed: int = 20261116
    model_dir: Path = DEFAULT_MODELS_DIR / "high_zoom_patch_generator"
    run_root: Path = DEFAULT_RUNS_DIR / "high_zoom_patch_generator"
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S_%f"))

    def __post_init__(self):
        if self.z_level < 11:
            raise ValueError("High-zoom generation requires z_level >= 11")
        if not 0 < self.patches_per_batch <= self.candidates_per_batch:
            raise ValueError("Need 0 < patches_per_batch <= candidates_per_batch")
        if self.source_map_size < 5 or self.calibration_samples < 2:
            raise ValueError("Need source_map_size >= 5 and calibration_samples >= 2")
        for name in ("num_steps", "log_every_steps", "image_every_steps", "checkpoint_every_steps", "preview_count"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        for name in ("coarse_loss_weight", "hyperplane_loss_weight", "fine_hyperplane_loss_weight",
                     "detail_loss_weight", "mean_loss_weight", "raw_std_loss_weight",
                     "critic_center_loss_weight", "critic_l1_loss_weight", "cap_stddevs"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not 0 < self.central_fraction <= 1:
            raise ValueError("central_fraction must be in (0, 1]")
        if not self.run_name or Path(self.run_name).name != self.run_name or self.run_name in (".", ".."):
            raise ValueError("run_name must be one directory name")

    @property
    def source_dir(self):
        if self.predecessor_dir is not None:
            return self.predecessor_dir
        if self.z_level == 11:
            return DEFAULT_DATA_DIR / "maps/z10"
        return DEFAULT_DATA_DIR / "high_zoom_patch_generator/maps" / f"z{self.z_level - 1}"

    @property
    def model_run_dir(self):
        return self.model_dir / f"z{self.z_level}" / self.run_name

    @property
    def run_dir(self):
        return self.run_root / f"z{self.z_level}" / self.run_name
