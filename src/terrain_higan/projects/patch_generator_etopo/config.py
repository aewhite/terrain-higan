"""Keep patch-generator settings and per-level artifact paths in one place.

Each training run selects one zoom level and its own model pair. Defaults use
the shared project roots, including local path overrides, rather than embedding
machine-specific data or output locations in the training code.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from terrain_higan.constants import DEFAULT_HYPERPLANE_LOSS_WEIGHT
from terrain_higan.etopo.dataloader import DEFAULT_ETOPO_BASE_DIR
from terrain_higan.models import parse_conv2d_layer_spec
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RUNS_DIR


MAX_ETOPO_Z_LEVEL = 10
MAX_Z_LEVEL = len(PATCH_SIZES) - 1
Z10_TARGET_ELEVATION_RANGE_M = (-10_773.0, 8_465.0)
EARTH_ELEVATION_RANGE_M = (-10_935.0, 8_848.0)

ENCODER_LAYER_SPECS_BY_PATCH_SIZE = {
    3: "c64/k3 c16/k3 c4/k3",
    4: "c128/k3 c32/k2/s2 c8/k3",
    6: "c128/k3 c32/k2/s2 c32/k3 c12/k2",
    8: "c128/k3 c64/k2/s2 c32/k3 c16/k3",
    10: "c128/k3 c64/k3/s2 c32/k3 c32/k3",
}
DEFAULT_GENERATOR_LAYER_SPECS = "c64/k3 c16/k3 c4/k1 c1/k1"
CRITIC_LAYER_SPECS_BY_PATCH_SIZE = {
    3: "c128/k3 c96/k1 c32/k1 c8/k1 c4/k1 c1/k1",
    4: "c128/k3 c96/k2 c32/k1 c8/k1 c4/k1 c1/k1",
    6: "c128/k3 c96/k2/s2 c32/k2 c8/k1 c4/k1 c1/k1",
    8: "c128/k3 c96/k2/s2 c32/k3 c8/k1 c4/k1 c1/k1",
    10: "c32/k3 c64/k2/s2 c128/k3 c256/k2 c64/k1 c16/k1 c4/k1 c1/k1",
}



def synthetic_target_elevation_range_m(z_level: int) -> tuple[float, float]:
    """Expand the z10 target range linearly to Earth's bounds at the final zoom."""
    if not MAX_ETOPO_Z_LEVEL <= z_level <= MAX_Z_LEVEL:
        raise ValueError(f"z_level must be in {MAX_ETOPO_Z_LEVEL}..{MAX_Z_LEVEL}")
    if z_level == MAX_ETOPO_Z_LEVEL:
        return Z10_TARGET_ELEVATION_RANGE_M
    progress = (z_level - MAX_ETOPO_Z_LEVEL) / (MAX_Z_LEVEL - MAX_ETOPO_Z_LEVEL)
    z10_min, z10_max = Z10_TARGET_ELEVATION_RANGE_M
    earth_min, earth_max = EARTH_ELEVATION_RANGE_M
    return z10_min + progress * (earth_min - z10_min), z10_max + progress * (earth_max - z10_max)


def validate_generator_layout(patch_size: int, encoder_specs: str, generator_specs: str) -> int:
    """Check the spatial-noise architecture and return its context-vector width."""
    encoder = [parse_conv2d_layer_spec(token) for token in encoder_specs.split()]
    generator = [parse_conv2d_layer_spec(token) for token in generator_specs.split()]
    if not encoder:
        raise ValueError("Generator encoder needs at least one context layer")
    if len(generator) < 3 or generator[-1][0] != 1:
        raise ValueError("Generator path needs two 3x3 layers and a 1x1 tail ending in one channel")
    for name, layers in (("encoder", encoder), ("local path", generator)):
        size, previous_channels = patch_size + 4, 3
        for index, (channels, kernel, stride, dilation) in enumerate(layers):
            if kernel not in (1, 2, 3) or previous_channels > 4 * channels:
                raise ValueError("Generator kernels must be at most 3 and channel decreases at most 4x")
            if name == "local path" and (kernel != (3 if index < 2 else 1) or stride != 1 or dilation != 1):
                raise ValueError("Generator path needs two valid stride-one 3x3 layers followed by 1x1 layers")
            size = (size - dilation * (kernel - 1) - 1) // stride + 1
            if size < 1:
                raise ValueError(f"Generator {name} layers exceed the input size")
            previous_channels = channels
        if size != (1 if name == "encoder" else patch_size):
            raise ValueError(f"Generator {name} must end at {'1x1' if name == 'encoder' else 'the target patch size'}")
    return encoder[-1][0]


@dataclass(frozen=True)
class PatchGeneratorConfig:
    z_level: int = 0
    device: str = "cuda"
    encoder_layer_specs: str | None = None
    generator_layer_specs: str = DEFAULT_GENERATOR_LAYER_SPECS
    critic_layer_specs: str | None = None
    candidates_per_batch: int = 16_384 * 4
    patches_per_batch: int = 512 * 4
    num_steps: int = 500_000
    minimum_steps: int = 50_000
    loss_lookback_steps: int = 10_000
    learning_rate: float = 1e-4
    scalar_learning_rate: float = 1e-3
    hyperplane_loss_weight: float = DEFAULT_HYPERPLANE_LOSS_WEIGHT
    drift_loss_weight: float = 1.0
    critic_center_loss_weight: float = 0.001
    critic_l1_loss_weight: float = 1e-5
    inverse_pdf_weight_central_fraction: float = 0.95
    inverse_pdf_weight_cap_stddevs: float = 5.0
    log_every_steps: int = 100
    image_every_steps: int = 2500
    preview_elevation_count: int = 16
    checkpoint_every_steps: int = 5000
    seed: int = 20260719
    base_dir: Path = DEFAULT_ETOPO_BASE_DIR
    analysis_dir: Path = DEFAULT_DATA_DIR / "stats"
    model_dir: Path = DEFAULT_MODELS_DIR / "patch_generator_etopo"
    predecessor_path: Path | None = None
    refiner_path: Path = DEFAULT_MODELS_DIR / "stochastic_patch_refiner/z10/latest/generator.pt"
    run_root: Path = DEFAULT_RUNS_DIR / "patch_generator_etopo"
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S_%f"))

    def __post_init__(self) -> None:
        if not 0 <= self.z_level <= MAX_Z_LEVEL:
            raise ValueError(f"z_level must be in 0..{MAX_Z_LEVEL}")
        if self.encoder_layer_specs is None:
            object.__setattr__(self, "encoder_layer_specs", ENCODER_LAYER_SPECS_BY_PATCH_SIZE[self.patch_size])
        validate_generator_layout(self.patch_size, self.encoder_layer_specs, self.generator_layer_specs)
        if self.critic_layer_specs is None:
            object.__setattr__(self, "critic_layer_specs", CRITIC_LAYER_SPECS_BY_PATCH_SIZE[self.patch_size])
        critic_layers = [parse_conv2d_layer_spec(token) for token in self.critic_layer_specs.split()]
        if len(critic_layers) < 2 or critic_layers[-1][1] != 1:
            raise ValueError("Critic needs a context layer and a final 1x1 score layer")
        previous_channels = 1
        remaining_size = self.patch_size
        for channels, kernel, stride, dilation in critic_layers:
            if kernel not in (1, 2, 3):
                raise ValueError("Critic kernels must be 1, 2, or 3")
            if previous_channels > 4 * channels:
                raise ValueError("Critic channels must not decrease by more than 4x per layer")
            previous_channels = channels
            remaining_size = (remaining_size - dilation * (kernel - 1) - 1) // stride + 1
            if remaining_size < 1:
                raise ValueError("Critic kernels, strides, and dilations exceed the selected patch size")
        if self.minimum_steps < 0 or self.minimum_steps > self.num_steps:
            raise ValueError("minimum_steps must be nonnegative and must not exceed num_steps")
        if self.loss_lookback_steps <= 0:
            raise ValueError("loss_lookback_steps must be positive")
        sizes = (self.candidates_per_batch, self.patches_per_batch, self.num_steps,
                 self.log_every_steps, self.image_every_steps, self.preview_elevation_count, self.checkpoint_every_steps)
        if min(sizes) <= 0:
            raise ValueError("Layer sizes, counts, and logging/checkpoint intervals must be positive")
        if self.z_level <= MAX_ETOPO_Z_LEVEL and self.patches_per_batch > self.candidates_per_batch:
            raise ValueError("patches_per_batch must not exceed candidates_per_batch")
        if self.scalar_learning_rate <= 0:
            raise ValueError("scalar_learning_rate must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.hyperplane_loss_weight < 0:
            raise ValueError("hyperplane_loss_weight must be nonnegative")
        if self.drift_loss_weight < 0:
            raise ValueError("drift_loss_weight must be nonnegative")
        if self.critic_center_loss_weight < 0:
            raise ValueError("critic_center_loss_weight must be nonnegative")
        if self.critic_l1_loss_weight < 0:
            raise ValueError("critic_l1_loss_weight must be nonnegative")
        if not 0 < self.inverse_pdf_weight_central_fraction <= 1 or self.inverse_pdf_weight_cap_stddevs < 0:
            raise ValueError("Invalid inverse-PDF sampling settings")

    @property
    def patch_size(self) -> int:
        return PATCH_SIZES[self.z_level]

    @property
    def dataset_z_level(self) -> int:
        return self.z_level

    @property
    def predecessor_checkpoint(self) -> Path:
        return self.predecessor_path or self.model_dir / f"z{self.z_level - 1}/latest/generator.pt"

    @property
    def run_dir(self) -> Path:
        return self.run_root / f"z{self.z_level}" / self.run_name

    @property
    def scalar_cache_path(self) -> Path:
        return self.model_dir / f"z{self.z_level}" / "scalar_parameters.json"

    @property
    def model_run_dir(self) -> Path:
        return self.model_dir / f"z{self.z_level}" / self.run_name

    @property
    def patch_mean_pdf_path(self) -> Path:
        return self.analysis_dir / f"z{self.z_level}" / "patch_mean_pdf.pt"
