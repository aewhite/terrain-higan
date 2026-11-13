from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from terrain_higan.constants import DEFAULT_HYPERPLANE_LOSS_WEIGHT, TERRAIN_STATS, upscaler_sin_cos_frequencies
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.models.patch_critic import CRITIC_LAYER_SPECS_BY_PATCH_SIZE
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR

METRIC_CONTEXT_MARGIN = 4
LARGE_MAP_PREVIEW_TARGET_SIZE = 2_048
Z0_MINIMUM_NOISE_SIZE = 48
MODEL_FILENAME = "upscaler.safetensors"
PT2_FILENAME = "upscaler.pt2"
ONNX_FILENAME = "upscaler.onnx"


def default_run_dir(level_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RUNS_DIR / f"zn_map_upscaler_{level_name}_{timestamp}"


@dataclass(frozen=True)
class ZnUpscalerLevelConfig:
    """Settings that identify one z(n-1) to zn transition."""

    z_level: int
    super_scaler: bool = False

    @property
    def level_name(self) -> str:
        return f"z{self.z_level}{'s' if self.super_scaler else ''}"

    @property
    def patch_size(self) -> int:
        return PATCH_SIZES[self.z_level]


Z_LEVEL_CONFIGS = [ZnUpscalerLevelConfig(z_level, super_scaler=z_level > 10) for z_level in range(1, 21)]


@dataclass(frozen=True)
class ZnUpscalerConfig:
    """Per-run model architecture, loss weights, optimization, and data settings."""

    z_level: int = 1
    device: str = "cuda"
    num_steps: int = 250_000
    minimum_steps: int = 60_000
    loss_lookback_steps: int = 10_000
    profile: bool = False
    profile_wait_steps: int = 20
    profile_warmup_steps: int = 3
    profile_active_steps: int = 10
    profile_shapes: bool = False
    profile_memory: bool = False
    profile_stacks: bool = False
    profile_only: bool = False
    # Model, optimizer, and loss settings are configured together for each run.
    model_layer_specs: str = "c256/k3 c256/k3/d2 shuffle/2 c64/k3 c16/k3 c4/k1 c1/k1"
    learning_rate: float = 1e-4
    adam_betas: tuple[float, float] = (0.0, 0.9)
    generator_hyperplane_loss_weight: float = DEFAULT_HYPERPLANE_LOSS_WEIGHT
    generator_residual_bounds_loss_weight: float = 1.00
    generator_residual_map_mean_loss_weight: float = 0.1
    generator_parent_mean_loss_weight: float = 0.1
    critic_center_loss_weight: float = 1.0
    critic_l1_loss_weight: float = 0.01
    base_dir: Path = DEFAULT_ETOPO_BASE_DIR
    reference_source: str = "real"
    patch_generator_path: Path | None = None
    scale_invariant_upscaler_path: Path | None = None
    patch_mean_pdf_path: Path | None = None
    inverse_pdf_weight_central_fraction: float = 0.95
    inverse_pdf_weight_cap_stddevs: float = 5.0
    log_every_steps: int = 100
    image_every_steps: int = 2500
    critic_extreme_patch_count: int = 16
    run_dir: Path = field(init=False)
    model_dir: Path = DEFAULT_MODELS_DIR / "zn_map_upscaler"
    maps_dir: Path = DEFAULT_DATA_DIR / "maps"
    analysis_dir: Path = DEFAULT_DATA_DIR / "stats"
    # Candidate count for predecessor maps.
    input_maps_per_batch: int = 8_192 * 2
    # Selected patches per population, shared by generator and critic training.
    patches_per_batch: int = 512
    input_map_loading_workers: int = 2
    input_map_total_samples: int = 1_048_576
    # Inference batch size for materializing map pools after training.
    input_map_generation_batch_size: int = 512
    input_map_size: int = 32
    large_map_preview_target_size: int = LARGE_MAP_PREVIEW_TARGET_SIZE
    z0_minimum_noise_size: int = Z0_MINIMUM_NOISE_SIZE

    def __post_init__(self) -> None:
        if self.reference_source not in ("frozen", "real"):
            raise ValueError("reference_source must be 'frozen' or 'real'")
        if self.patch_generator_path is None:
            object.__setattr__(self, "patch_generator_path", self.model_dir.parent / "patch_generator_etopo"
                               / f"z{self.z_level}" / "latest/generator.pt")
        if self.scale_invariant_upscaler_path is None:
            object.__setattr__(self, "scale_invariant_upscaler_path", self.model_dir.parent
                               / "scale_invariant_upscaler/latest/generator.pt")
        if min(self.generator_hyperplane_loss_weight, self.generator_parent_mean_loss_weight,
               self.critic_center_loss_weight, self.critic_l1_loss_weight) < 0:
            raise ValueError("Hyperplane, parent mean, and critic regularizer weights must be nonnegative")
        if self.patch_mean_pdf_path is None:
            object.__setattr__(self, "patch_mean_pdf_path", self.analysis_dir / f"z{self.z_level}" / "patch_mean_pdf.pt")
        if self.input_map_loading_workers <= 0:
            raise ValueError("input_map_loading_workers must be positive")
        if self.critic_extreme_patch_count <= 0:
            raise ValueError("critic_extreme_patch_count must be positive")
        if self.minimum_steps < 0:
            raise ValueError("minimum_steps must be non-negative")
        if not self.profile_only and self.minimum_steps > self.num_steps:
            raise ValueError("num_steps must cover minimum_steps")
        if self.loss_lookback_steps <= 0:
            raise ValueError("loss_lookback_steps must be positive")
        if self.profile_only and not self.profile:
            raise ValueError("profile_only requires profile=True")
        if self.profile:
            if self.profile_wait_steps < 0 or self.profile_warmup_steps < 0 or self.profile_active_steps <= 0:
                raise ValueError("profile wait/warmup steps must be non-negative and active steps positive")
            if self.num_steps < self.profile_total_steps:
                raise ValueError("num_steps must cover the complete profiling window")
        if not 1 <= self.z_level <= len(Z_LEVEL_CONFIGS):
            raise ValueError(f"z_level must be in 1..{len(Z_LEVEL_CONFIGS)}, got {self.z_level}")
        if self.patch_size % 2:
            raise ValueError("target patch size must be even")
        if (
                self.input_maps_per_batch <= 0
                or self.input_map_total_samples <= 0
                or self.input_map_generation_batch_size <= 0
                or self.input_map_size <= 0
                or self.large_map_preview_target_size <= 16
                or self.z0_minimum_noise_size <= 0
        ):
            raise ValueError(
                "input map batch sizes, total samples, and map size must be positive"
            )
        if self.input_map_total_samples % self.input_maps_per_batch:
            raise ValueError(
                "input_map_total_samples must be divisible by input_maps_per_batch"
            )
        if not 0 < self.patches_per_batch <= self.input_maps_per_batch:
            raise ValueError("patches_per_batch must be positive and no greater than input_maps_per_batch")
        object.__setattr__(self, "run_dir", default_run_dir(self.level_name))

    @property
    def profile_total_steps(self) -> int:
        return self.profile_wait_steps + self.profile_warmup_steps + self.profile_active_steps

    @property
    def level_config(self) -> ZnUpscalerLevelConfig:
        return Z_LEVEL_CONFIGS[self.z_level - 1]

    @property
    def patch_size(self) -> int:
        return PATCH_SIZES[self.z_level]

    @property
    def super_scaler(self) -> bool:
        return self.level_config.super_scaler

    @property
    def stats_z_level(self) -> int:
        return self.z_level

    @property
    def dataset_z_level(self) -> int:
        return min(self.z_level, 10)

    @property
    def level_name(self) -> str:
        return self.level_config.level_name

    @property
    def predecessor_level_name(self) -> str:
        return Z_LEVEL_CONFIGS[self.z_level - 2].level_name if self.z_level > 1 else "z0"

    @property
    def input_map_source_dir(self) -> Path:
        return self.maps_dir / self.predecessor_level_name

    @property
    def output_map_dir(self) -> Path:
        return self.maps_dir / self.level_name

    @property
    def input_metric_patch_size(self) -> int:
        return self.patch_size // 2 + 1

    @property
    def residual_limits(self) -> tuple[float, float]:
        stats = TERRAIN_STATS[self.stats_z_level]
        return stats.dataset_minimum_raw_residual, stats.dataset_maximum_raw_residual

    @property
    def sin_cos_frequencies(self) -> tuple[float, float]:
        return upscaler_sin_cos_frequencies(TERRAIN_STATS[self.stats_z_level].patch_deviation_divisor)

    @property
    def critic_layer_specs(self) -> str:
        return CRITIC_LAYER_SPECS_BY_PATCH_SIZE[self.patch_size]

    @property
    def model_run_dir(self) -> Path:
        return self.model_dir / self.level_name / self.run_dir.name

    @property
    def model_path(self) -> Path:
        return self.model_run_dir / MODEL_FILENAME

    @property
    def pt2_path(self) -> Path:
        return self.model_run_dir / PT2_FILENAME

    @property
    def onnx_path(self) -> Path:
        return self.model_run_dir / ONNX_FILENAME

    @property
    def input_map_patch_mean_pdf_path(self) -> Path:
        return self.analysis_dir / f"z{self.z_level}" / f"{self.level_name}_input_map_patch_mean_pdf.pt"

    @property
    def siu_input_scale_path(self) -> Path:
        return self.analysis_dir / f"z{self.z_level}" / "siu_input_scale.json"

    @property
    def predecessor_model_paths(self) -> tuple[Path, ...]:
        return tuple(
            self.model_dir / level.level_name / "latest" / MODEL_FILENAME
            for level in Z_LEVEL_CONFIGS[:self.z_level - 1]
        )

    @property
    def z0_pt2_path(self) -> Path:
        return self.model_dir.parent / "z0_generator" / "latest" / "generator.pt2"
