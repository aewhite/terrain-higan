"""Training settings and project-relative artifacts for the shared upscaler."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import math

from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR
from terrain_higan.constants import DEFAULT_HYPERPLANE_LOSS_WEIGHT
from terrain_higan.models.zn_training_constants import PATCH_SIZES


SUPPORTED_Z_LEVELS = tuple(z for z in range(11) if PATCH_SIZES[z] == 10)


@dataclass
class ScaleInvariantUpscalerConfig:
    device: str = "cuda:0"
    z_level: int = 10  # Default inference/export level; training scales each sample by its own level.
    z_levels: tuple[int, ...] = (8, 9, 10)
    candidates_per_level: int = 16384
    patches_per_batch: int = 1536
    num_steps: int = 50_000
    minimum_steps: int = 50000
    loss_lookback_steps: int = 10000
    learning_rate: float = 1e-4
    hyperplane_loss_weight: float = DEFAULT_HYPERPLANE_LOSS_WEIGHT
    parent_mean_loss_weight: float = 1.0  # MSE of uncorrected decoder 2x2 means, in raw model units.
    critic_center_loss_weight: float = 0.001
    critic_l1_loss_weight: float = 1e-5
    inverse_pdf_weight_central_fraction: float = 0.95
    inverse_pdf_weight_cap_stddevs: float = 5.0
    log_every_steps: int = 100
    image_every_steps: int = 2500
    checkpoint_every_steps: int = 5000
    preview_count: int = 16
    seed: int = 20261109
    base_dir: Path = DEFAULT_ETOPO_BASE_DIR
    analysis_dir: Path = DEFAULT_DATA_DIR / "stats"
    model_dir: Path = DEFAULT_MODELS_DIR / "scale_invariant_upscaler"
    run_root: Path = DEFAULT_RUNS_DIR / "scale_invariant_upscaler"
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S_%f"))

    def __post_init__(self):
        self.z_levels = tuple(self.z_levels)
        if not self.z_levels or len(set(self.z_levels)) != len(self.z_levels):
            raise ValueError("z_levels must be nonempty and contain no duplicates")
        if any(z not in SUPPORTED_Z_LEVELS for z in self.z_levels):
            raise ValueError(f"z_levels must select physical 10x10 levels from {SUPPORTED_Z_LEVELS}")
        if self.patches_per_batch <= 0 or self.patches_per_batch % len(self.z_levels):
            raise ValueError("patches_per_batch must be positive and divisible by the number of z_levels")
        if self.candidates_per_level < self.patches_per_batch // len(self.z_levels):
            raise ValueError("Each level needs at least as many candidates as selected patches")
        if min(self.num_steps, self.loss_lookback_steps, self.log_every_steps, self.image_every_steps,
               self.checkpoint_every_steps, self.preview_count) <= 0:
            raise ValueError("Step counts and logging intervals must be positive")
        if not 0 <= self.minimum_steps <= self.num_steps:
            raise ValueError("minimum_steps must be within the training duration")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        for name in ("hyperplane_loss_weight", "parent_mean_loss_weight",
                     "critic_center_loss_weight", "critic_l1_loss_weight", "inverse_pdf_weight_cap_stddevs"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.inverse_pdf_weight_central_fraction <= 1:
            raise ValueError("inverse_pdf_weight_central_fraction must be in (0, 1]")

    @property
    def run_dir(self):
        return self.run_root / self.run_name

    @property
    def model_run_dir(self):
        return self.model_dir / self.run_name
