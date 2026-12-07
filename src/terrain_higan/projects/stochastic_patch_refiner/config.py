"""Per-zoom training settings and project-relative artifact paths."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import math

from terrain_higan.constants import MAX_MAIN_REFINER_Z_LEVEL
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_FABDEM_BASE_DIR, DEFAULT_FABDEM_STATS_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR
from terrain_higan.projects.zn_map_upscaler.config import Z_LEVEL_CONFIGS


SOURCE_Z_LEVELS = {"etopo": range(1, 11), "fabdem": range(11, 15), "main": range(11, MAX_MAIN_REFINER_Z_LEVEL + 1)}
PATH_OPTIONS = ("base_dir", "analysis_dir", "model_dir", "run_root", "maps_dir",
                "predecessor_refiner_path", "fabdem_refiner_path", "router_path")


@dataclass(frozen=True)
class PatchRefinerConfig:
    z_level: int = 10
    device: str = "cuda:0"
    candidates_per_batch: int = 16384
    patches_per_batch: int = 512
    num_steps: int = 100_000
    learning_rate: float = 1e-4
    hyperplane_loss_weight: float | None = None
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
    base_dir: Path | None = None
    analysis_dir: Path | None = None
    model_dir: Path | None = None
    run_root: Path | None = None
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    source: str | None = None
    maps_dir: Path = DEFAULT_DATA_DIR / "maps"
    input_map_size: int = 32
    calibration_sample_size: int = 100_000
    predecessor_refiner_path: Path | None = None
    fabdem_refiner_path: Path | None = None
    router_path: Path | None = None

    def __post_init__(self):
        source = self.source
        if source is None:
            source = "etopo" if self.z_level < 11 else "fabdem"
            object.__setattr__(self, "source", source)
        if source not in SOURCE_Z_LEVELS or self.z_level not in SOURCE_Z_LEVELS[source]:
            raise ValueError("Patch refiner source must be ETOPO for z1–z10 or FABDEM/main for z11–z14")
        if self.hyperplane_loss_weight is None:
            object.__setattr__(self, "hyperplane_loss_weight", 0.0 if self.critic_interpolation_loss_weight else 1.0)
        fabdem = source == "fabdem"
        model_root = DEFAULT_MODELS_DIR / "stochastic_patch_refiner"
        run_root = DEFAULT_RUNS_DIR / "stochastic_patch_refiner"
        paths = {
            "base_dir": DEFAULT_FABDEM_BASE_DIR if fabdem else DEFAULT_ETOPO_BASE_DIR,
            "analysis_dir": DEFAULT_FABDEM_STATS_DIR if fabdem else DEFAULT_DATA_DIR / "stats",
            "model_dir": model_root / "fabdem" if fabdem else model_root,
            "run_root": run_root / "fabdem" if fabdem else run_root,
            "maps_dir": DEFAULT_DATA_DIR / "maps",
        }
        for name, path in paths.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, path)
        if source == "main":
            dependencies = {
                "predecessor_refiner_path": self.model_dir / f"z{self.z_level - 1}/latest/generator.pt",
                "fabdem_refiner_path": self.model_dir / f"fabdem/z{self.z_level}/latest/generator.pt",
                "router_path": self.model_dir.parent / f"patch_refiner_router/z{self.z_level}/latest/router.pt",
            }
            for name, path in dependencies.items():
                if getattr(self, name) is None:
                    object.__setattr__(self, name, path)
            if self.input_map_size < self.patch_size // 2 or self.calibration_sample_size <= 0:
                raise ValueError("Need maps that fit a 5x5 parent and a positive calibration sample size")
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
    def predecessor_name(self):
        return Z_LEVEL_CONFIGS[self.z_level - 2].level_name if self.z_level > 1 else "z0"

    @property
    def model_level_dir(self):
        return self.model_dir / f"z{self.z_level}"

    @property
    def model_run_dir(self):
        return self.model_level_dir / self.run_name

    @property
    def run_dir(self):
        return self.run_root / f"z{self.z_level}" / self.run_name
