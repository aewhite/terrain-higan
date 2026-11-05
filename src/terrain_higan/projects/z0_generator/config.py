from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from terrain_higan.constants import DEFAULT_HYPERPLANE_LOSS_WEIGHT
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.etopo.normalization import (
    GENERATOR_OUTPUT_RANGE_M as Z0_OUTPUT_RANGE_M,
    generator_output_clip_range as default_generator_output_clip_range,
)
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR

CONTEXT_LAYER_SPECS = "c32/k3 c64/k3/d3 c128/k3/d2"
FINALIZATION_LAYER_SPECS = "c64/k3 c16/k3 c4/k1 c1/k1"
CONTEXT_SHRINK = sum(2 * dilation for dilation in (1, 3, 2))
GENERATOR_SHRINK = CONTEXT_SHRINK + 2 + 2
GENERATOR_STATE_DICT_FILENAME = "generator.safetensors"
GENERATOR_PT2_FILENAME = "generator.pt2"
GENERATOR_ONNX_FILENAME = "generator.onnx"
GENERATOR_METADATA_FILENAME = "metadata.json"


def default_run_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RUNS_DIR / f"z0_{timestamp}"


@dataclass(frozen=True)
class Z0GeneratorConfig:
    device: str = "cuda"
    z_level: int = 0
    patch_size: int = 3
    generated_size: int = 188
    generated_images_per_batch: int = 4
    patches_per_batch: int = 1024
    num_steps: int = 100_000
    minimum_steps: int = 20_000
    loss_lookback_steps: int = 10_000
    elevation_min_improvement_percent: float = 1.0
    seed: int = 20260719
    generator_learning_rate: float = 1e-4
    discriminator_learning_rate: float = 1e-4
    generator_adam_betas: tuple[float, float] = (0.0, 0.9)
    discriminator_adam_betas: tuple[float, float] = (0.0, 0.9)
    generator_adversarial_loss_weight: float = 1.0
    generator_elevation_loss_weight: float = 1.0
    generator_hyperplane_loss_weight: float = DEFAULT_HYPERPLANE_LOSS_WEIGHT
    critic_center_loss_weight: float = 1.0
    critic_l1_loss_weight: float = 0.01
    base_dir: Path = DEFAULT_ETOPO_BASE_DIR
    reference_source: str = "frozen"
    patch_generator_path: Path | None = None
    real_candidates_per_batch: int = 16_384
    inverse_pdf_weight_central_fraction: float = 0.95
    inverse_pdf_weight_cap_stddevs: float = 5.0
    patch_mean_pdf_path: Path = DEFAULT_DATA_DIR / "analysis/z0_patch_mean_pdf.pt"
    hyperplanes_path: Path = DEFAULT_DATA_DIR / "analysis/z0_patch_hyperplanes.pt"
    log_every_steps: int = 100
    image_every_steps: int = 2500
    run_dir: Path = field(default_factory=default_run_dir)
    model_dir: Path = DEFAULT_MODELS_DIR / "z0_generator"
    generator_output_clip_range: tuple[float, float] = field(default_factory=default_generator_output_clip_range)

    def __post_init__(self) -> None:
        if self.reference_source not in ("frozen", "real"):
            raise ValueError("reference_source must be 'frozen' or 'real'")
        if self.patch_generator_path is None:
            object.__setattr__(self, "patch_generator_path", self.model_dir.parent
                               / "patch_generator_etopo/z0/latest/generator.pt")
        if self.minimum_steps < 0 or self.minimum_steps > self.num_steps:
            raise ValueError("minimum_steps must be nonnegative and must not exceed num_steps")
        if self.loss_lookback_steps <= 0:
            raise ValueError("loss_lookback_steps must be positive")
        if not 0 <= self.elevation_min_improvement_percent <= 100:
            raise ValueError("elevation_min_improvement_percent must be in [0, 100]")
        if self.z_level != 0 or self.patch_size != 3:
            raise ValueError("Z0 training requires z_level=0 and patch_size=3")
        if self.generated_images_per_batch < 1 or self.patches_per_batch < 1024:
            raise ValueError("Training requires positive image count and at least 1024 patches per population")
        if self.real_candidates_per_batch < self.patches_per_batch:
            raise ValueError("real_candidates_per_batch must cover patches_per_batch")
        if not 0 < self.inverse_pdf_weight_central_fraction <= 1 or self.inverse_pdf_weight_cap_stddevs < 0:
            raise ValueError("Invalid inverse-PDF sampling settings")
        if self.patches_per_batch % self.generated_images_per_batch:
            raise ValueError("patches_per_batch must be divisible by generated_images_per_batch")
        if self.generated_size < self.patch_size or (self.generated_size // self.patch_size) ** 2 < self.patches_per_image:
            raise ValueError("generated_size must provide enough non-overlapping patches per image")
        if min(self.generator_adversarial_loss_weight, self.generator_elevation_loss_weight,
               self.generator_hyperplane_loss_weight, self.critic_center_loss_weight, self.critic_l1_loss_weight) < 0:
            raise ValueError("Loss weights must be nonnegative")

    @property
    def noise_size(self) -> int:
        return self.generated_size + GENERATOR_SHRINK

    @property
    def model_run_dir(self) -> Path:
        return self.model_dir / self.run_dir.name

    @property
    def pt2_path(self) -> Path:
        return self.model_run_dir / GENERATOR_PT2_FILENAME

    @property
    def state_dict_path(self) -> Path:
        return self.model_run_dir / GENERATOR_STATE_DICT_FILENAME

    @property
    def onnx_path(self) -> Path:
        return self.model_run_dir / GENERATOR_ONNX_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.model_run_dir / GENERATOR_METADATA_FILENAME

    @property
    def patches_per_image(self) -> int:
        return self.patches_per_batch // self.generated_images_per_batch
