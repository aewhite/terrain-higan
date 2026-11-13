"""Mean-preserving reconstruction with zoom-calibrated residual variation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models import deep_conv2d
from terrain_higan.models.patch_critic import CRITIC_LAYER_SPECS_BY_PATCH_SIZE
from terrain_higan.models.upscaling import upscale_input_map_2x
from terrain_higan.etopo.normalization import asinh_patch_deviations


# Inverse asinh divisors in shared z0 units, fitted to transformed population
# std=1 on 125k mean-balanced parents per zoom; see calibrate_patch_scales.py.
PATCH_SCALES = {7: 12.61101385849501, 8: 16.806962752719166,
                9: 25.409010467293626, 10: 36.84281135108094}
# Residual asinh divisors after scaling by the fixed parent multiplier.
RESIDUAL_LOG_SCALE_SLOPE = -0.08132507479226513
RESIDUAL_LOG_SCALE_INTERCEPT = -0.47442925933976243


def residual_output_scale(
    z_level: float | torch.Tensor, *, log_slope: float = RESIDUAL_LOG_SCALE_SLOPE,
    log_intercept: float = RESIDUAL_LOG_SCALE_INTERCEPT,
) -> float | torch.Tensor:
    """Fitted residual asinh divisor; reconstruct from linear model output."""
    log_scale = log_slope * z_level + log_intercept
    return log_scale.exp() if isinstance(log_scale, torch.Tensor) else math.exp(log_scale)


def patch_moments(patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Population moments, with finite std gradients even for exactly flat patches."""
    return patches.mean(dim=(2, 3), keepdim=True), patches.std(dim=(2, 3), correction=0, keepdim=True)


def normalize_patches(patches: torch.Tensor, scale: float | torch.Tensor = 1.) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the map critic's asinh transform with a fixed zoom scale."""
    return asinh_patch_deviations(patches, 1 / scale)


def normalize_residual_inputs(residuals: torch.Tensor) -> torch.Tensor:
    """Compress centered model-space residuals identically for both loss populations."""
    return asinh_patch_deviations(residuals, 1.)[0]


def center_residual_blocks(residuals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove each 2x2 mean, retaining the removed means for a training penalty."""
    block_means = F.avg_pool2d(residuals, 2)
    centered = residuals - block_means.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    return centered, block_means


def model_space_residuals(targets: torch.Tensor, inputs: torch.Tensor, divisor: float | torch.Tensor,
                          *, patch_scale: float | torch.Tensor) -> torch.Tensor:
    """Invert reconstruction and remove numerical parent-mean leakage from targets."""
    residuals = (targets - upscale_input_map_2x(inputs)) * patch_scale * divisor
    return center_residual_blocks(residuals)[0]


class ScaleInvariantUpscaler(nn.Module):
    noise_shape = (1, 15, 15)

    def __init__(
        self, z_level: int = 10, *,
        residual_log_scale_slope: float = RESIDUAL_LOG_SCALE_SLOPE,
        residual_log_scale_intercept: float = RESIDUAL_LOG_SCALE_INTERCEPT,
        patch_scales: dict[int, float] | None = None,
    ) -> None:
        super().__init__()
        self.z_level = z_level
        self.residual_log_scale_slope = residual_log_scale_slope
        self.residual_log_scale_intercept = residual_log_scale_intercept
        self.patch_scale_by_z = dict(PATCH_SCALES if patch_scales is None else patch_scales)
        self.register_buffer("patch_scale_table", torch.tensor(
            [self.patch_scale_by_z.get(z, 0.) for z in range(21)], dtype=torch.float64,
        ))
        self.architecture = dict(z_level=z_level,
                                 residual_log_scale_slope=residual_log_scale_slope,
                                 residual_log_scale_intercept=residual_log_scale_intercept,
                                 patch_scales=self.patch_scale_by_z)
        self.residual_divisor = 1 / residual_output_scale(
            z_level, log_slope=residual_log_scale_slope, log_intercept=residual_log_scale_intercept,
        )
        # Losslessly pack 15x15 noise into nine 5x5 channels, then encode it
        # together with terrain: 5 -> 3 -> 1, followed by a 128 -> 32 k1 layer.
        self.noise_pack = nn.PixelUnshuffle(3)
        self.context_encoder_first = ContextAwareConv2d(10, 64, context_channels=1, kernel_size=3)
        self.context_encoder = nn.Sequential(
            nn.LeakyReLU(), *deep_conv2d(64, "c128/k3 c32/k1"),
        )
        axis = torch.linspace(-2, 2, 15)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y))[None])
        # 15 -> 13 -> 11 -> 10. All channel decreases use k1 and are <=4x.
        self.decoder_first = ContextAwareConv2d(4, 64, context_channels=32, kernel_size=3)
        self.decoder_tail = nn.Sequential(
            nn.LeakyReLU(), *deep_conv2d(64, "c64/k3 c16/k1 c16/k2 c4/k1 c1/k1")[:-1],
        )
        # Activate mean/context conditioning from the first optimization step.
        nn.init.normal_(self.context_encoder_first.linear.weight, std=0.02)
        nn.init.normal_(self.decoder_first.linear.weight, std=0.02)

    def predict_residuals(self, normalized: torch.Tensor, mean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Predict raw-unit residuals with zero means in every 2x2 parent block."""
        return center_residual_blocks(self.predict_raw_residuals(normalized, mean, noise))[0]

    def predict_raw_residuals(self, normalized: torch.Tensor, mean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Decode with the original mean as the only scalar context."""
        context_inputs = torch.cat((normalized, self.noise_pack(noise)), dim=1)
        context = self.context_encoder(self.context_encoder_first(context_inputs, mean.flatten(1))).flatten(1)
        local = torch.cat((F.interpolate(normalized, scale_factor=3, mode="nearest"),
                           noise, self.coordinates.expand(normalized.shape[0], -1, -1, -1)), dim=1)
        return self.decoder_tail(self.decoder_first(local, context))

    def residual_divisors(self, z_levels: torch.Tensor) -> torch.Tensor:
        """Per-sample reconstruction scales; zoom never enters a learned layer."""
        levels = z_levels.to(dtype=self.coordinates.dtype)
        scale = residual_output_scale(levels, log_slope=self.residual_log_scale_slope,
                                      log_intercept=self.residual_log_scale_intercept)
        return scale.reciprocal().reshape(-1, 1, 1, 1)

    def patch_scales(self, z_levels: torch.Tensor) -> torch.Tensor:
        scales = self.patch_scale_table[z_levels].to(dtype=self.coordinates.dtype)
        if not torch.compiler.is_compiling() and (scales <= 0).any():
            raise ValueError("Calibrate and register the fixed patch scale for this zoom from predecessor maps")
        return scales.reshape(-1, 1, 1, 1)

    @property
    def patch_scale(self) -> float:
        return self.patch_scale_by_z[self.z_level]

    def set_patch_scale(self, z_level: int, scale: float) -> None:
        """Register a generated level's calibration before inference."""
        self.patch_scale_by_z[z_level] = scale
        self.patch_scale_table[z_level] = scale

    def forward(self, patches: torch.Tensor, noise: torch.Tensor,
                z_levels: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_residuals(patches, noise, z_levels)
        return output

    def forward_with_residuals(
        self, patches: torch.Tensor, noise: torch.Tensor, z_levels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return terrain and block-centered model residuals before reconstruction scaling."""
        output, residual, _ = self.forward_for_training(patches, noise, z_levels)
        return output, residual

    def forward_for_training(
        self, patches: torch.Tensor, noise: torch.Tensor, z_levels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expose corrected residuals and uncorrected block means in one decoder pass."""
        scale = self.patch_scales(z_levels)
        normalized, mean = normalize_patches(patches, scale)
        raw_residual = self.predict_raw_residuals(normalized, mean, noise)
        residual, block_means = center_residual_blocks(raw_residual)
        divisor = self.residual_divisors(z_levels)
        # Reconstruct in original elevation units from the unchanged baseline.
        output = upscale_input_map_2x(patches) + residual / divisor / scale
        return output, residual, block_means


class PatchCritic(nn.Module):
    """Compare asinh residual pairs with a common asinh base and mean context."""

    def __init__(self) -> None:
        super().__init__()
        self.first = ContextAwareConv2d(3, 128, context_channels=1, kernel_size=3)
        tail = " ".join(CRITIC_LAYER_SPECS_BY_PATCH_SIZE[10].split()[1:])
        self.network = nn.Sequential(nn.LeakyReLU(), *deep_conv2d(128, tail, activation=nn.LeakyReLU)[:-1])
        nn.init.normal_(self.first.linear.weight, std=0.02)

    def forward(self, residuals: torch.Tensor, base: torch.Tensor,
                mean: torch.Tensor) -> torch.Tensor:
        return self.network(self.first(torch.cat((residuals, base), dim=1), mean.flatten(1))).flatten(1)


class PatchHyperplanes(nn.Module):
    """Project asinh-transformed model-space residuals onto unit directions."""

    def __init__(self, count: int = 16) -> None:
        super().__init__()
        self.register_buffer("directions", torch.zeros(count, 100))

    @torch.no_grad()
    def refresh(self) -> None:
        self.directions.copy_(F.normalize(torch.randn_like(self.directions), dim=1))

    def forward(self, residuals: torch.Tensor) -> torch.Tensor:
        return residuals.flatten(1) @ self.directions.T
