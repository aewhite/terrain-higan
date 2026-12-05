"""Per-zoom training settings and project-relative artifact paths."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import math

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR


@dataclass(frozen=True)
class PatchRefinerConfig:
    z_level: int = 10
    device: str = "cuda:0"
    candidates_per_batch: int = 16384
    patches_per_batch: int = 512
    num_steps: int = 100_000
    learning_rate: float = 1e-4
    hyperplane_loss_weight: float = 1.0
    parent_mean_loss_weight: float = 1.0
    critic_center_loss_weight: float = 0.001
    critic_l1_loss_weight: float = 1e-5
    critic_interpolation_loss_weight: float = 1.0
    augment_real_patches: bool = False
    central_fraction: float = 0.95
    cap_stddevs: float = 5.0
    log_every_steps: int = 100
    image_every_steps: int = 2500
    checkpoint_every_steps: int = 5000
    preview_count: int = 16
    seed: int = 20261115
    base_dir: Path = DEFAULT_ETOPO_BASE_DIR
    analysis_dir: Path = DEFAULT_DATA_DIR / "stats"
    model_dir: Path = DEFAULT_MODELS_DIR / "stochastic_patch_refiner"
    run_root: Path = DEFAULT_RUNS_DIR / "stochastic_patch_refiner"
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S_%f"))

    def __post_init__(self):
        if not 1 <= self.z_level <= 10:
            raise ValueError("Patch refiner zoom must be between 1 and 10")
        if not 0 < self.patches_per_batch <= self.candidates_per_batch:
            raise ValueError("Need 0 < patches_per_batch <= candidates_per_batch")
        for name in ("num_steps", "log_every_steps", "image_every_steps", "checkpoint_every_steps", "preview_count"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        for name in ("hyperplane_loss_weight", "parent_mean_loss_weight",
                     "critic_center_loss_weight", "critic_l1_loss_weight", "critic_interpolation_loss_weight",
                     "cap_stddevs"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not 0 < self.central_fraction <= 1:
            raise ValueError("central_fraction must be in (0, 1]")
        if not self.run_name or Path(self.run_name).name != self.run_name or self.run_name in (".", ".."):
            raise ValueError("run_name must be a single directory name")

    @property
    def patch_size(self):
        return PATCH_SIZES[self.z_level]

    @property
    def model_level_dir(self):
        return self.model_dir / f"z{self.z_level}"

    @property
    def model_run_dir(self):
        return self.model_level_dir / self.run_name

    @property
    def run_dir(self):
        return self.run_root / f"z{self.z_level}" / self.run_name
