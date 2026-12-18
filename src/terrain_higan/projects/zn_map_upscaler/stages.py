from terrain_higan.dataset_stats import load_elevation_normalization
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.etopo.sampling import select_pdf_weighted_values
from terrain_higan.etopo.dct_scaling import MAGNITUDE_FLOOR, dct_basis
from terrain_higan.etopo.normalization import denormalize_elevation
from terrain_higan.inference.units import meters_per_pixel
from terrain_higan.models.cardinal_differences import CardinalDifferences
from terrain_higan.models.patch_critic import CriticPatchFeatures, PatchCritic
from terrain_higan.projects.z0_generator.config import GENERATOR_SHRINK
from terrain_higan.projects.z0_generator.export import EXPORT_MINIMUM_INPUT_SIZE
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner, frozen_refinement
from terrain_higan.training.real_patches import random_crops, random_rotate_and_flip
from terrain_higan.projects.zn_map_upscaler.config import (
    LARGE_MAP_PREVIEW_TARGET_SIZE,
    METRIC_CONTEXT_MARGIN,
    Z0_MINIMUM_NOISE_SIZE,
)
from terrain_higan.projects.zn_map_upscaler.critic_previews import make_scored_patch_grid
from terrain_higan.projects.zn_map_upscaler.geometry import center_crop
from terrain_higan.projects.zn_map_upscaler.models import (
    _CONVOLUTION_SHRINK,
    ZnUpscalerModel,
)
from terrain_higan.projects.zn_map_upscaler.save import load_zn_map_upscaler
from terrain_higan.projects.zn_map_upscaler.profiling import profile_range
from terrain_higan.training import TrainingContext
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes, sorted_hyperplane_loss
from terrain_higan.training.patch_losses import critic_loss_components, generator_adversarial_loss
from terrain_higan.training.checkpoints import BestWeightsCheckpoint
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.training.loss_trend import LossTrendStage
from terrain_higan.visualization import make_logging_image_grid
from terrain_higan.visualization.terrain import DEFAULT_MAX_ELEV_M, DEFAULT_MIN_ELEV_M

@dataclass(frozen=True)
class CriticInterpolationScoreChanges:
    """Signed changes from the generated patch's mean critic score."""

    target: torch.Tensor
    toward: torch.Tensor
    away: torch.Tensor


@dataclass
class ZnUpscalerStepData:
    """Maps/patches use shared z0-normalized elevations; residuals are differences,
    not meters. Training publishes detached diagnostics after both updates.
    """

    candidate_patches: torch.Tensor = field(init=False)
    etopo_candidate_patches: torch.Tensor = field(init=False)
    pooled_fabdem_patches: torch.Tensor = field(init=False)
    pooled_etopo_patches: torch.Tensor = field(init=False)
    real_patches: torch.Tensor = field(init=False)
    input_map: torch.Tensor = field(init=False)
    denormalized_residuals: torch.Tensor = field(init=False)
    denormalized_residual_patches: torch.Tensor = field(init=False)
    output_map: torch.Tensor = field(init=False)
    generated_patches: torch.Tensor = field(init=False)
    real_scores: torch.Tensor = field(init=False)
    fake_scores: torch.Tensor = field(init=False)
    generator_adversarial_loss: torch.Tensor = field(init=False)
    generator_hyperplane_loss: torch.Tensor = field(init=False)
    real_probe_scores: torch.Tensor = field(init=False)
    generated_probe_scores: torch.Tensor = field(init=False)
    real_critic_features: torch.Tensor = field(init=False)
    generated_critic_features: torch.Tensor = field(init=False)
    critic_adversarial_loss: torch.Tensor = field(init=False)
    critic_center_loss: torch.Tensor = field(init=False)
    critic_l1_loss: torch.Tensor = field(init=False)
    critic_interpolation_loss: torch.Tensor = field(init=False)
    raw_output: torch.Tensor = field(init=False)
    cardinal_difference_asinh_divisor: torch.Tensor = field(init=False)
    generator_parent_mean_mse: torch.Tensor = field(init=False)
    generator_parent_mean_loss: torch.Tensor = field(init=False)
    generator_parent_mean_contribution: torch.Tensor = field(init=False)
    generator_loss: torch.Tensor = field(init=False)
    critic_loss: torch.Tensor = field(init=False)
    input_metric_patches: torch.Tensor = field(init=False)
    reference_input_patches: torch.Tensor = field(init=False)
    output_metric_rows: torch.Tensor = field(init=False)
    output_metric_columns: torch.Tensor = field(init=False)
    output_patch_offsets: tuple[torch.Tensor, torch.Tensor] | None = None
    interpolation_score_changes: CriticInterpolationScoreChanges | None = None
    interpolation_reference_range_scales: tuple[torch.Tensor, torch.Tensor] | None = None
    fabdem_matched: torch.Tensor | None = None
    etopo_matched: torch.Tensor | None = None
    reference_retained_slots: torch.Tensor = field(init=False)
    reference_range_scales: torch.Tensor = field(init=False)
    reference_parent_means_m: torch.Tensor = field(init=False)
    fabdem_candidate_means_m: torch.Tensor = field(init=False)
    etopo_candidate_means_m: torch.Tensor = field(init=False)
    skip_training: bool = False


class MaterializedInputMapStage:
    """Select balanced metric crops and their convolution context from z(n-1) maps."""

    def __init__(
            self,
            *,
            maps_dir: Path,
            z_level: int,
            source_level_name: str | None = None,
            maps_per_batch: int,
            metric_patch_size: int,
            input_map_patch_mean_pdf: torch.Tensor,
            selected_patch_count: int,
            inverse_pdf_weight_central_fraction: float,
            inverse_pdf_weight_cap_stddevs: float,
            device: torch.device,
            loading_workers: int = 2,
    ) -> None:
        self._z_level = z_level
        source_dir = maps_dir / (source_level_name or f"z{z_level - 1}")
        self._map_paths = tuple(sorted(source_dir.glob("maps_*.npy")))
        if not self._map_paths:
            raise FileNotFoundError(f"No materialized map batches found in {source_dir}")
        if selected_patch_count > maps_per_batch:
            raise ValueError(
                f"selected_patch_count {selected_patch_count} exceeds maps_per_batch {maps_per_batch}"
            )
        self._maps_per_batch = maps_per_batch
        self._metric_patch_size = metric_patch_size
        # Bilinear interpolation needs a neighboring parent cell beyond the convolution halo.
        self._context_margin = METRIC_CONTEXT_MARGIN + 1
        self._input_map_patch_mean_pdf = input_map_patch_mean_pdf
        self._selected_patch_count = selected_patch_count
        self._central_fraction = inverse_pdf_weight_central_fraction
        self._cap_stddevs = inverse_pdf_weight_cap_stddevs
        self._device = device
        self._stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="input-maps")
            if self._stream is not None else None
        )
        self._staging_executor = (
            ThreadPoolExecutor(max_workers=loading_workers, thread_name_prefix="input-map-staging")
            if self._stream is not None else None
        )
        self._pinned_buffers = [[], []]
        self._transfer_events = [None, None]
        self._next_buffer_index = 0
        self._prefetched_batch = None
        self._file_index = 0
        self._map_offset = 0
        self._current_maps = None
        self._valid_rows = None
        self._valid_columns = None

    def run(self, context: TrainingContext[ZnUpscalerStepData]) -> None:
        with profile_range("input_maps/load_to_device"):
            maps, valid_rows, valid_columns = self._load_map_batch()
        with profile_range("input_maps/sample_metric_crops"):
            rows, columns = self._sample_metric_coordinates(valid_rows, valid_columns)
            map_indices = torch.arange(self._maps_per_batch, device=self._device)
            metric_patches = _extract_patches(
                maps, map_indices, rows, columns, self._metric_patch_size,
            )
        with profile_range("input_maps/metric_means"):
            metric_means = metric_patches.mean(dim=(1, 2, 3))
        with profile_range("input_maps/pdf_selection"):
            selected_indices = select_pdf_weighted_values(
                metric_means,
                self._input_map_patch_mean_pdf,
                sample_count=self._selected_patch_count,
                central_fraction=self._central_fraction,
                cap_stddevs=self._cap_stddevs,
            )
        with profile_range("input_maps/gather_context"):
            context.step_data.input_map = _extract_patches(
                maps,
                selected_indices,
                rows[selected_indices] - self._context_margin,
                columns[selected_indices] - self._context_margin,
                self._metric_patch_size + 2 * self._context_margin,
            )
            context.step_data.input_metric_patches = metric_patches[selected_indices]
            context.step_data.output_metric_rows = torch.zeros(
                self._selected_patch_count, dtype=torch.long, device=self._device,
            )
            context.step_data.output_metric_columns = torch.zeros(
                self._selected_patch_count, dtype=torch.long, device=self._device,
            )

    def _load_map_batch(self) -> tuple[torch.Tensor, int, int]:
        if self._stream is None:
            return self._read_map_batch()
        if self._prefetched_batch is None:
            self._prefetch_next()
        with profile_range("input_maps/wait_for_prefetch"):
            maps, valid_rows, valid_columns, ready = self._prefetched_batch.result()
        self._prefetched_batch = None
        current_stream = torch.cuda.current_stream(self._device)
        current_stream.wait_event(ready)
        maps.record_stream(current_stream)
        self._prefetch_next()
        return maps, valid_rows, valid_columns

    def _prefetch_next(self) -> None:
        buffer_index = self._next_buffer_index
        self._next_buffer_index = 1 - buffer_index
        self._prefetched_batch = self._executor.submit(
            copy_context().run, self._prefetch_map_batch, buffer_index,
        )

    def _prefetch_map_batch(self, buffer_index: int):
        previous_transfer = self._transfer_events[buffer_index]
        if previous_transfer is not None:
            previous_transfer.synchronize()
        with torch.cuda.stream(self._stream):
            maps, valid_rows, valid_columns = self._read_map_batch(
                self._pinned_buffers[buffer_index],
            )
            ready = torch.cuda.Event()
            ready.record(self._stream)
        self._transfer_events[buffer_index] = ready
        return maps, valid_rows, valid_columns, ready

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
            self._staging_executor.shutdown(wait=True, cancel_futures=True)
            self._staging_executor = None
            self._stream.synchronize()
            self._prefetched_batch = None
            self._pinned_buffers = [[], []]
        self._current_maps = None

    def _read_map_batch(
            self, pinned_buffers: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, int, int]:
        remaining = self._maps_per_batch
        parts = []
        pending_files = []
        if self._current_maps is not None:
            count = min(remaining, self._current_maps.shape[0] - self._map_offset)
            parts.append(self._current_maps[self._map_offset:self._map_offset + count])
            remaining -= count
            self._map_offset += count
            if self._map_offset == self._current_maps.shape[0]:
                self._current_maps = None
                self._map_offset = 0
                self._file_index = (self._file_index + 1) % len(self._map_paths)
        while remaining:
            path = self._map_paths[self._file_index]
            maps = np.load(path, mmap_mode="c")
            self._valid_rows, self._valid_columns = self._validate_maps(path, maps)
            cpu_maps = torch.from_numpy(maps)
            staged = None
            if pinned_buffers is not None:
                buffer_index = len(pending_files)
                if buffer_index == len(pinned_buffers):
                    pinned_buffers.append(torch.empty_like(cpu_maps, pin_memory=True))
                elif pinned_buffers[buffer_index].shape != cpu_maps.shape:
                    pinned_buffers[buffer_index] = torch.empty_like(cpu_maps, pin_memory=True)
                staged = self._staging_executor.submit(
                    copy_context().run, self._stage_file, cpu_maps, pinned_buffers[buffer_index],
                )
                cpu_maps = pinned_buffers[buffer_index]
            count = min(remaining, maps.shape[0])
            pending_files.append((cpu_maps, staged, count))
            remaining -= count
            if count == maps.shape[0]:
                self._file_index = (self._file_index + 1) % len(self._map_paths)
            else:
                self._map_offset = count
        for cpu_maps, staged, count in pending_files:
            if staged is not None:
                staged.result()
            with profile_range("input_maps/file_to_device"):
                maps = cpu_maps.to(self._device, non_blocking=True)
            parts.append(maps[:count])
            if count < maps.shape[0]:
                self._current_maps = maps
        maps = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return maps, self._valid_rows, self._valid_columns

    @staticmethod
    def _stage_file(cpu_maps: torch.Tensor, pinned_maps: torch.Tensor) -> None:
        with profile_range("input_maps/stage_pinned"):
            pinned_maps.copy_(cpu_maps)

    def _validate_maps(self, path: Path, maps: np.ndarray) -> tuple[int, int]:
        if maps.ndim != 4 or maps.shape[1] != 1:
            raise ValueError(f"Expected B1HW maps in {path}, got {maps.shape}")
        if maps.shape[0] == 0:
            raise ValueError(f"No maps in {path}")
        valid_rows = maps.shape[-2] - self._metric_patch_size - 2 * self._context_margin + 1
        valid_columns = maps.shape[-1] - self._metric_patch_size - 2 * self._context_margin + 1
        if valid_rows <= 0 or valid_columns <= 0:
            raise ValueError(
                f"Cannot sample {self._metric_patch_size}x{self._metric_patch_size} metric patches "
                f"with a {self._context_margin}-cell context margin from {path} "
                f"with shape {maps.shape}"
            )

        return valid_rows, valid_columns

    def _sample_metric_coordinates(
            self, valid_rows: int, valid_columns: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = torch.randint(valid_rows, (self._maps_per_batch,), device=self._device)
        columns = torch.randint(valid_columns, (self._maps_per_batch,), device=self._device)
        return rows + self._context_margin, columns + self._context_margin


class ZnUpscalerLargeMapPreviewStage:
    """Log a frozen z0-to-zn inference chain at approximately 2048 pixels."""

    def __init__(
            self,
            writer: SummaryWriter,
            *,
            z_level: int,
            model: ZnUpscalerModel,
            z0_pt2_path: Path,
            predecessor_model_paths: tuple[Path, ...],
            image_every_steps: int,
            device: torch.device,
            target_size: int = LARGE_MAP_PREVIEW_TARGET_SIZE,
            z0_minimum_noise_size: int = Z0_MINIMUM_NOISE_SIZE,
    ) -> None:
        self._writer = writer
        self._z_level = z_level
        self._model = model
        self._z0_model = torch.export.load(z0_pt2_path).module().to(device)
        self._predecessor_models = tuple(
            load_zn_map_upscaler(path).to(device).eval()
            for path in predecessor_model_paths
        )
        self._image_every_steps = image_every_steps
        self._device = device
        self._target_size = target_size
        self._z0_noise_size = calculate_large_map_z0_noise_size(
            z_level,
            target_size,
            minimum_noise_size=z0_minimum_noise_size,
        )

    def run(self, context: TrainingContext[ZnUpscalerStepData]) -> None:
        if context.step_number % self._image_every_steps != 0:
            return
        was_training = self._model.training
        self._model.eval()
        try:
            with profile_range("preview/inference"), torch.inference_mode():
                large_map = render_preview_tiled(
                    self._z0_model,
                    torch.randn(1, 1, self._z0_noise_size, self._z0_noise_size, device=self._device)
                )
                upscalers = (*self._predecessor_models, self._model)
                for upscaler_index, upscaler in enumerate(upscalers, start=1):
                    remaining_upscalers = self._z_level - upscaler_index + 1
                    large_map = center_crop(
                        large_map,
                        calculate_large_map_input_size(
                            remaining_upscalers,
                            self._target_size,
                        ),
                    )
                    large_map = render_preview_tiled(
                        upscaler,
                        large_map,
                        torch.randn(
                            1,
                            4,
                            large_map.shape[-2],
                            large_map.shape[-1],
                            device=self._device,
                            dtype=large_map.dtype,
                        ),
                    )
                large_map = center_crop(large_map, self._target_size)
        finally:
            self._model.train(was_training)
        with profile_range("preview/image_write"):
            self._writer.add_image(
                "images/large_scale_output_map",
                make_logging_image_grid(large_map, max_images=1, upscale_factor=1).cpu(),
                context.step_number,
            )
            self._writer.add_image(
                "images/large_scale_output_slope",
                _preview_slope(large_map, self._z_level).cpu(),
                context.step_number,
            )


def _preview_slope(elevations: torch.Tensor, zoom: int) -> torch.Tensor:
    """Render local slope angle linearly from black at 0° to white at 90°."""
    center = elevations[..., :-1, :-1]
    dx = elevations[..., :-1, 1:] - center
    dy = elevations[..., 1:, :-1] - center
    scale = load_elevation_normalization().std_m / meters_per_pixel(zoom)
    return (torch.hypot(dx, dy) * scale).atan()[0] * (2 / math.pi)


@torch.inference_mode()
def render_preview_tiled(
        model: torch.nn.Module,
        input_map: torch.Tensor,
        noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stitch 64x64 output tiles using the same input and noise convolution context."""
    scale = 1 if noise is None else 2
    shrink = GENERATOR_SHRINK if noise is None else _CONVOLUTION_SHRINK
    minimum_input_size = EXPORT_MINIMUM_INPUT_SIZE if noise is None else shrink // scale + 1
    # Interior upscaler tiles need a parent neighbor beyond the usual convolution context.
    context = int(noise is not None)
    input_height, input_width = input_map.shape[-2:]
    height, width = scale * input_height - shrink, scale * input_width - shrink
    output = input_map.new_empty((input_map.shape[0], 1, height, width))
    for row in range(0, height, 64):
        row_end = min(row + 64, height)
        input_row_end = min(input_height, (row_end + shrink) // scale + context)
        input_row_start = min(max(0, row // scale - context), input_row_end - minimum_input_size)
        input_rows = slice(input_row_start, input_row_end)
        tile_row_start = row - scale * input_row_start
        for column in range(0, width, 64):
            column_end = min(column + 64, width)
            input_column_end = min(input_width, (column_end + shrink) // scale + context)
            input_column_start = min(max(0, column // scale - context), input_column_end - minimum_input_size)
            input_columns = slice(input_column_start, input_column_end)
            tile_column_start = column - scale * input_column_start
            tile_input = input_map[..., input_rows, input_columns]
            tile = (
                model(tile_input) if noise is None
                else model(tile_input, noise[..., input_rows, input_columns])
            )
            output[..., row:row_end, column:column_end] = tile[
                ...,
                tile_row_start:tile_row_start + row_end - row,
                tile_column_start:tile_column_start + column_end - column,
            ]
    return output


def parent_mean_loss(output_window: torch.Tensor, parent_window: torch.Tensor) -> torch.Tensor:
    """Compare all aligned 2×2 child blocks with their selected parent window."""
    return F.mse_loss(F.avg_pool2d(output_window, 2, 2), parent_window.detach())


class ZnUpscalerLossTrendStage(LossTrendStage):
    """Compare completed loss windows for early stopping."""

    def __init__(
        self, lookback_steps: int = 10_000, *, minimum_steps: int = 50_000,
    ) -> None:
        losses = ("generator_hyperplane_loss", "generator_parent_mean_loss")
        super().__init__(
            lookback_steps, minimum_steps=minimum_steps,
            minimize=losses,
        )
        self._best_means: tuple[float, ...] | None = None

    def run(self, context: TrainingContext[ZnUpscalerStepData]) -> None:
        if not context.step_data.skip_training:
            super().run(context)

    def _comparison_window(self, means: tuple[float, ...]) -> tuple[float, ...] | None:
        best = self._best_means
        self._best_means = means if best is None else tuple(map(min, best, means))
        return best


def select_reference_parents(data: ZnUpscalerStepData, parent_size: int) -> torch.Tensor:
    with profile_range("references/select_parent_patches"):
        parents, rows, columns = random_crops(data.input_metric_patches, parent_size)
        data.reference_input_patches = parents
        data.output_patch_offsets = (2 * rows, 2 * columns)
    return parents


class RefineReferencePatchesStage:
    """Create z11+ references from parent-aligned crops of the selected inputs."""

    def __init__(self, refiner: PatchRefiner, *, augment_real_patches: bool = False) -> None:
        self._augment_real_patches = augment_real_patches
        self.refiner = refiner.eval().requires_grad_(False)

    @torch.no_grad()
    def run(self, context: TrainingContext[ZnUpscalerStepData]) -> None:
        data = context.step_data
        patches = select_reference_parents(data, self.refiner.parent_size)
        with profile_range("references/refiner_forward"):
            refined = frozen_refinement(self.refiner, patches)
        with profile_range("references/augmentation"):
            data.real_patches = random_rotate_and_flip(refined) if self._augment_real_patches else refined


class ZnUpscalerTrainStage:
    def __init__(
        self, *, model: ZnUpscalerModel, critic: PatchCritic,
        probes: RandomHyperplanes, patch_features: CriticPatchFeatures, model_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer, patch_size: int, patches_per_batch: int,
        hyperplane_loss_weight: float,
        critic_center_loss_weight: float, critic_l1_loss_weight: float,
        parent_mean_loss_weight: float,
        critic_interpolation_loss_weight: float = 0.0,
        refiner: PatchRefiner | None = None,
        interpolation_targets: Callable[[ZnUpscalerStepData, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        residual_geometric_mean: float = 1.0,
        checkpoint: BestWeightsCheckpoint | None = None,
    ) -> None:
        self._model, self._critic = model, critic
        self._model_parameters = tuple(model.parameters())
        self._critic_parameters = tuple(critic.parameters())
        self._probes = probes
        self._model_optimizer, self._critic_optimizer = model_optimizer, critic_optimizer
        self._patch_size, self._patches_per_batch = patch_size, patches_per_batch
        self._hyperplane_loss_weight = hyperplane_loss_weight
        self._patch_features = patch_features
        self._parent_mean_loss_weight = parent_mean_loss_weight
        self._residual_scale_squared = residual_geometric_mean ** 2
        self._checkpoint = checkpoint
        self._critic_center_loss_weight, self._critic_l1_loss_weight = critic_center_loss_weight, critic_l1_loss_weight
        if critic_interpolation_loss_weight and refiner is None and interpolation_targets is None:
            raise ValueError("Critic interpolation requires a frozen patch refiner or measured targets")
        self._critic_interpolation_loss_weight = critic_interpolation_loss_weight
        self._refiner = refiner
        self._interpolation_targets = interpolation_targets

    def _refiner_interpolation_loss(
        self, generated_patches: torch.Tensor, fake_scores: torch.Tensor,
        refiner_noise: torch.Tensor,
    ) -> tuple[torch.Tensor, CriticInterpolationScoreChanges]:
        with torch.no_grad():
            pooled = F.avg_pool2d(generated_patches.detach(), 2)
            refined = frozen_refinement(self._refiner, pooled, noise=refiner_noise)
        return self._critic_interpolation_loss(generated_patches, fake_scores, refined)

    def _critic_interpolation_loss(
        self, generated_patches: torch.Tensor, fake_scores: torch.Tensor, targets: torch.Tensor,
    ) -> tuple[torch.Tensor, CriticInterpolationScoreChanges]:
        if targets.shape[0] == 0:
            empty = fake_scores.new_empty(0)
            return fake_scores.new_zeros(()), CriticInterpolationScoreChanges(empty, empty, empty)
        with torch.no_grad():
            target_scores = self._critic(self._patch_features(targets)).mean(dim=1)
            baseline = fake_scores.mean(dim=1)
            target_change = target_scores - baseline
            indices = (baseline < target_scores).nonzero(as_tuple=True)[0]
            baseline = baseline[indices]
            if indices.numel() == 0:
                return fake_scores.new_zeros(()), CriticInterpolationScoreChanges(target_change, baseline, baseline)
            fraction = torch.rand_like(baseline)[:, None, None, None]
            fake = generated_patches[indices]
            offset = fraction * (targets[indices] - fake)
            neighbors = torch.cat((fake + offset, fake - offset))
            features = self._patch_features(neighbors)
        toward, away = self._critic(features).mean(dim=1).chunk(2)
        toward_change, away_change = toward - baseline, away - baseline
        loss = 0.5 * (F.relu(-toward_change) + F.relu(away_change)).mean()
        return loss, CriticInterpolationScoreChanges(target_change, toward_change.detach(), away_change.detach())

    def run(self, context: TrainingContext[ZnUpscalerStepData]) -> None:
        data = context.step_data
        if data.skip_training:
            return
        input_map = data.input_map
        real_patches = data.real_patches.detach()
        with profile_range("train/noise"):
            noise = torch.randn(input_map.shape[0], 4, *input_map.shape[2:],
                                dtype=input_map.dtype, device=input_map.device)
        self._model_optimizer.zero_grad(set_to_none=True)
        with profile_range("train/generator_forward"):
            training_maps = self._model(input_map, noise)
            raw = training_maps[:, :1]
            output_maps = training_maps[:, 1:]
            output_region_size = 2 * data.input_metric_patches.shape[-1]
            metric_outputs = center_crop(output_maps[:, :2], output_region_size)
        with profile_range("train/generated_patch_extraction"):
            row_offset = (output_maps.shape[-2] - output_region_size) // 2
            column_offset = (output_maps.shape[-1] - output_region_size) // 2
            rows = data.output_metric_rows + row_offset
            columns = data.output_metric_columns + column_offset
            if data.output_patch_offsets is None:
                output_patches, patch_rows, patch_columns = sample_patches_from_regions(
                    output_maps, rows=rows, columns=columns,
                    region_size=output_region_size, patch_size=self._patch_size,
                )
            else:
                patch_rows = rows + data.output_patch_offsets[0]
                patch_columns = columns + data.output_patch_offsets[1]
                output_patches = _extract_patches(
                    output_maps, torch.arange(output_maps.shape[0], device=output_maps.device),
                    patch_rows, patch_columns, self._patch_size,
                )
            residual_patches, generated_patches = output_patches[:, :2].split(1, dim=1)
            if data.fabdem_matched is None and generated_patches.shape[0] != self._patches_per_batch:
                raise ValueError("Selected input count must match patches_per_batch")
        if real_patches.shape != generated_patches.shape:
            raise ValueError("Real and generated patch shapes/counts must match")
        with profile_range("train/generated_residual_losses"):
            parent_output = metric_outputs[:, 1:]
            parent_mse = parent_mean_loss(parent_output, data.input_metric_patches)
            parent_mean = parent_mse / self._residual_scale_squared
            parent_contribution = self._parent_mean_loss_weight * parent_mean
        with profile_range("train/patch_normalization"):
            features = self._patch_features(torch.cat((real_patches, generated_patches)))
            real_features, generated_features = features.chunk(2)
        with profile_range("train/critic_forward"):
            self._critic_optimizer.zero_grad(set_to_none=True)
            real_scores, fake_scores = self._critic(features).chunk(2)
            critic_adversarial, center, l1 = critic_loss_components(real_scores, fake_scores)
            critic_loss = (critic_adversarial + self._critic_center_loss_weight * center
                           + self._critic_l1_loss_weight * l1)
        with profile_range("train/generator_adversarial"):
            adversarial = generator_adversarial_loss(fake_scores)
        with profile_range("train/hyperplanes"):
            self._probes.refresh()
            generated_probes = self._probes(generated_features)
            real_probes = self._probes(real_features).detach()
            hyperplane = sorted_hyperplane_loss(generated_probes, real_probes)
            generator_loss = (adversarial + self._hyperplane_loss_weight * hyperplane
                              + parent_contribution)
        interpolation = critic_loss.new_zeros(())
        if self._critic_interpolation_loss_weight:
            with profile_range("train/critic_interpolation"):
                if self._interpolation_targets is not None:
                    with torch.no_grad():
                        slots, targets = self._interpolation_targets(data, generated_patches.detach())
                    interpolation, data.interpolation_score_changes = self._critic_interpolation_loss(
                        generated_patches[slots], fake_scores[slots], targets,
                    )
                else:
                    noise_rows = patch_rows + (2 * noise.shape[-2] - output_maps.shape[-2]) // 2
                    noise_columns = patch_columns + (2 * noise.shape[-1] - output_maps.shape[-1]) // 2
                    refiner_noise = _extract_refiner_noise(noise, noise_rows, noise_columns, self._patch_size)
                    interpolation, data.interpolation_score_changes = self._refiner_interpolation_loss(
                        generated_patches, fake_scores, refiner_noise,
                    )
                critic_loss = critic_loss + self._critic_interpolation_loss_weight * interpolation
        with profile_range("train/generator_gradients"):
            model_gradients = torch.autograd.grad(generator_loss, self._model_parameters, retain_graph=True)
        with profile_range("train/critic_gradients"):
            critic_gradients = torch.autograd.grad(critic_loss, self._critic_parameters)
        with profile_range("train/check_finite"):
            gradient_maximum = torch.nn.utils.get_total_norm(model_gradients + critic_gradients, norm_type=math.inf)
            checks = torch.stack((raw.detach().abs().amax(), generator_loss.detach(),
                                  critic_loss.detach(), gradient_maximum)).isfinite()
            if not checks.all().item():
                names = ("raw residual activations", "generator loss", "critic loss", "parameter gradients")
                bad = ", ".join(name for name, finite in zip(names, checks.tolist()) if not finite)
                raise FloatingPointError(f"Step {context.step_number}: nonfinite {bad} before optimizer updates")
        if self._checkpoint is not None:
            self._checkpoint.consider(context.step_number, parent_mse)
        with profile_range("train/assign_gradients"):
            assign_gradients(self._model_parameters, model_gradients)
            assign_gradients(self._critic_parameters, critic_gradients)
        with profile_range("train/generator_optimizer"):
            self._model_optimizer.step()
            self._model_optimizer.zero_grad(set_to_none=True)
        with profile_range("train/critic_optimizer"):
            self._critic_optimizer.step()
            self._critic_optimizer.zero_grad(set_to_none=True)

        data.denormalized_residuals, data.output_map = metric_outputs.detach().split(1, dim=1)
        data.cardinal_difference_asinh_divisor = self._model.cardinal_difference_asinh_divisor.detach().clone()
        for name, value in (
            ("denormalized_residual_patches", residual_patches), ("real_patches", real_patches),
            ("generated_patches", generated_patches),
            ("real_critic_features", real_features), ("generated_critic_features", generated_features),
            ("real_probe_scores", real_probes), ("generated_probe_scores", generated_probes),
            ("real_scores", real_scores), ("fake_scores", fake_scores),
            ("generator_adversarial_loss", adversarial), ("generator_hyperplane_loss", hyperplane),
            ("raw_output", raw),
            ("generator_parent_mean_mse", parent_mse),
            ("generator_parent_mean_loss", parent_mean),
            ("generator_parent_mean_contribution", parent_contribution),
            ("generator_loss", generator_loss), ("critic_loss", critic_loss),
            ("critic_adversarial_loss", critic_adversarial), ("critic_center_loss", center), ("critic_l1_loss", l1),
            ("critic_interpolation_loss", interpolation),
        ):
            setattr(data, name, value.detach())


class ZnUpscalerTensorBoardStage:
    def __init__(
            self,
            writer: SummaryWriter,
            *,
            log_every_steps: int,
            image_every_steps: int,
            critic_extreme_patch_count: int = 16,
            dct_patch_size: int | None = None,
    ) -> None:
        self._writer = writer
        self._log_every_steps = log_every_steps
        self._image_every_steps = image_every_steps
        self._critic_extreme_patch_count = critic_extreme_patch_count
        self._cardinal_differences = CardinalDifferences()
        self._dct_basis = torch.from_numpy(dct_basis(dct_patch_size)) if dct_patch_size is not None else None

    def run(self, context: TrainingContext[ZnUpscalerStepData]) -> None:
        data = context.step_data
        if data.fabdem_matched is not None and context.step_number % self._log_every_steps == 0:
            matched = torch.stack((data.fabdem_matched, data.etopo_matched))
            counts = torch.cat((matched.sum(dim=1), matched[:, data.reference_retained_slots].sum(dim=1)))
            fabdem_count, etopo_count, fabdem_retained, etopo_retained = counts.tolist()
            parent_count = matched.shape[1]
            for source, count, retained in (("fabdem", fabdem_count, fabdem_retained),
                                            ("etopo", etopo_count, etopo_retained)):
                self._writer.add_scalar(f"references/{source}_fraction", count / parent_count, context.step_number)
                self._writer.add_scalar(f"references/{source}_matched_count", count, context.step_number)
                self._writer.add_scalar(f"references/{source}_retained_count", retained, context.step_number)
            unmatched_fraction = (parent_count - fabdem_count - etopo_count) / parent_count
            self._writer.add_scalar("references/unmatched_fraction", unmatched_fraction, context.step_number)
        if data.skip_training:
            return
        if context.step_number % self._log_every_steps == 0:
            with profile_range("logging/scalars"):
                self._log_scalars(context.step_data, context.step_number)
                if self._dct_basis is not None:
                    self._log_dct(context.step_data, context.step_number)
            with profile_range("logging/histograms"):
                self._log_histograms(context.step_data, context.step_number)

        if context.step_number % self._image_every_steps == 0:
            with profile_range("logging/images"):
                self._log_images(context.step_data, context.step_number)

    @torch.no_grad()
    def _log_scalars(self, step_data: ZnUpscalerStepData, step_number: int) -> None:
        losses = (
            ("loss/generator", step_data.generator_loss),
            ("loss/generator_adversarial", step_data.generator_adversarial_loss),
            ("loss/generator_hyperplane", step_data.generator_hyperplane_loss),
            ("loss/generator_parent_mean_mse", step_data.generator_parent_mean_mse),
            ("loss/generator_parent_mean", step_data.generator_parent_mean_loss),
            ("loss/generator_parent_mean_weighted", step_data.generator_parent_mean_contribution),
            ("loss/critic", step_data.critic_loss),
            ("loss/critic_adversarial", step_data.critic_adversarial_loss),
            ("loss/critic_center", step_data.critic_center_loss),
            ("loss/critic_l1", step_data.critic_l1_loss),
            ("loss/critic_interpolation", step_data.critic_interpolation_loss),
        )
        for tag, loss in losses:
            self._writer.add_scalar(tag, loss.item(), step_number)

        if (changes := step_data.interpolation_score_changes) is not None:
            generated_count = len(step_data.generated_patches)
            self._writer.add_scalar(
                "critic_interpolation/eligible_fraction", changes.toward.numel() / generated_count, step_number,
            )
            if step_data.fabdem_matched is not None:
                self._writer.add_scalar(
                    "critic_interpolation/matched_fraction", changes.target.numel() / generated_count, step_number,
                )

        block_means_meters = F.avg_pool2d(step_data.denormalized_residuals, 2, 2) * load_elevation_normalization().std_m
        parent_height, parent_width = (size // 2 for size in step_data.output_map.shape[-2:])
        row_start = (step_data.input_metric_patches.shape[-2] - parent_height) // 2
        column_start = (step_data.input_metric_patches.shape[-1] - parent_width) // 2
        parent_map = step_data.input_metric_patches[
            ..., row_start:row_start + parent_height, column_start:column_start + parent_width
        ]
        output_parent_drift_meters = (
            F.avg_pool2d(step_data.output_map, 2, 2) - parent_map
        ) * load_elevation_normalization().std_m
        diagnostics = (
            ("normalization/raw_mean", step_data.raw_output.mean()),
            ("normalization/raw_std", step_data.raw_output.std(correction=0)),
            ("normalization/real_mean", step_data.real_critic_features[:, 1:].mean()),
            ("normalization/real_std", step_data.real_critic_features[:, 1:].std(correction=0)),
            ("residuals/block_mean_meters_mean", block_means_meters.mean()),
            ("residuals/block_mean_meters_rms", block_means_meters.square().mean().sqrt()),
            ("consistency/output_parent_drift_meters_mean", output_parent_drift_meters.mean()),
            ("consistency/output_parent_drift_meters_rms", output_parent_drift_meters.square().mean().sqrt()),
        )
        for tag, value in diagnostics:
            self._writer.add_scalar(tag, value.item(), step_number)

    @torch.no_grad()
    def _log_dct(self, data: ZnUpscalerStepData, step: int) -> None:
        patches = torch.cat((data.real_patches, data.generated_patches)).double().squeeze(1)
        basis = self._dct_basis.to(device=patches.device)
        centered = patches - patches.mean(dim=(-2, -1), keepdim=True)
        coefficients = (basis @ centered @ basis.T).flatten(1)[:, 1:]
        logs = coefficients.abs().clamp_min(MAGNITUDE_FLOOR).log()
        batch_means = logs.reshape(2, len(data.real_patches), -1).mean(dim=1).tolist()
        for population, values in zip(("real", "generated"), batch_means):
            for index, value in enumerate(values, start=1):
                row, column = divmod(index, len(basis))
                self._writer.add_scalar(f"dct/{population}/r{row}_c{column}", value, step)

    def _log_histograms(self, step_data: ZnUpscalerStepData, step_number: int) -> None:
        histograms = (
            ("residuals/denormalized", step_data.denormalized_residuals),
            ("elevations/real", step_data.real_patches),
            ("elevations/generated", step_data.generated_patches),
            ("elevations/real_means", step_data.real_patches.mean(dim=(2, 3))),
            ("elevations/generated_means", step_data.generated_patches.mean(dim=(2, 3))),
            ("scores/critic_real", step_data.real_scores),
            ("scores/critic_fake", step_data.fake_scores),
        )
        for tag, values in histograms:
            self._writer.add_histogram(tag, values, step_number)
        if step_data.fabdem_matched is not None:
            fabdem, etopo = step_data.fabdem_matched, step_data.etopo_matched
            parent_means = step_data.reference_parent_means_m
            for source, mask in (("fabdem", fabdem), ("etopo", etopo), ("unmatched", ~(fabdem | etopo))):
                means = parent_means[mask]
                if means.numel():
                    self._writer.add_histogram(f"references/{source}_parent_means_m", means, step_number)
            retained = step_data.reference_retained_slots
            for source, mask in (("fabdem", fabdem), ("etopo", etopo)):
                scales = step_data.reference_range_scales[mask[retained]]
                if scales.numel():
                    self._writer.add_histogram(f"references/{source}_range_scale", scales, step_number)
        if (scales_by_source := step_data.interpolation_reference_range_scales) is not None:
            for source, scales in zip(("fabdem", "etopo"), scales_by_source):
                if scales.numel():
                    self._writer.add_histogram(f"critic_interpolation/{source}_range_scale", scales, step_number)
        if (changes := step_data.interpolation_score_changes) is not None:
            if changes.target.numel():
                source = "refiner" if step_data.fabdem_matched is None else "target"
                self._writer.add_histogram(f"critic_interpolation/{source}_delta", changes.target, step_number)
            if changes.toward.numel():
                self._writer.add_histogram("critic_interpolation/toward_delta", changes.toward, step_number)
                self._writer.add_histogram("critic_interpolation/away_delta", changes.away, step_number)
        for index in range(step_data.real_probe_scores.shape[1]):
            self._writer.add_histogram(f"probes/{index}/real", step_data.real_probe_scores[:, index], step_number)
            self._writer.add_histogram(f"probes/{index}/generated", step_data.generated_probe_scores[:, index], step_number)

    def _log_images(self, step_data: ZnUpscalerStepData, step_number: int) -> None:
        self._log_critic_extremes(step_data, step_number)
        terrain_images = (
            ("images/input_maps", step_data.input_map, 16, 4),
            ("images/input_metric_patches", step_data.input_metric_patches, 16, 16),
            ("images/output_maps", step_data.output_map, 16, 6),
            ("images/generated_patches", step_data.generated_patches, 64, 24),
        )
        for tag, maps, max_images, upscale_factor in terrain_images:
            self._writer.add_image(
                tag,
                make_logging_image_grid(
                    maps, max_images=max_images, upscale_factor=upscale_factor,
                ).cpu(),
                step_number,
            )

        fine_input = F.interpolate(step_data.input_map[:16], scale_factor=2, mode="bilinear", align_corners=False)
        self._cardinal_differences.to(fine_input)
        for name, grid in (("input_map", fine_input), ("output_map", step_data.output_map[:16])):
            center = grid[..., 1:-1, 1:-1]
            differences = (self._cardinal_differences(grid) / step_data.cardinal_difference_asinh_divisor).asinh()
            self._log_cardinal_images(
                name, center, differences, step_number, max_images=16, upscale_factor=2,
            )

        real_patches = step_data.real_patches
        real_features = step_data.real_critic_features
        previews = [("real_patches", real_patches, real_features)]
        if step_data.fabdem_matched is not None:
            fabdem, etopo = step_data.fabdem_matched, step_data.etopo_matched
            retained = step_data.reference_retained_slots
            for source, mask in (("fabdem", fabdem[retained]), ("etopo", etopo[retained])):
                patches = real_patches[mask]
                if len(patches):
                    previews.append((f"real_patches_{source}", patches, real_features[mask]))
        for name, patches, features in previews:
            self._writer.add_image(
                f"images/{name}",
                make_logging_image_grid(patches, max_images=64, upscale_factor=24).cpu(),
                step_number,
            )
            self._log_cardinal_images(
                name, features[:, :1], features[:, 1:], step_number,
                max_images=64, upscale_factor=24,
            )
        generated = step_data.generated_critic_features
        self._log_cardinal_images(
            "generated_patches", generated[:, :1], generated[:, 1:], step_number,
            max_images=64, upscale_factor=24,
        )

    def _log_cardinal_images(
        self, name: str, elevation: torch.Tensor, differences: torch.Tensor, step_number: int,
        *, max_images: int, upscale_factor: int,
    ) -> None:
        height = _display_height(elevation[:max_images])
        values = (differences[:max_images].clamp(-1.0, 1.0) + 1.0) / 2.0
        north, east, south, west = values.split(1, dim=1)
        for directions, first, second in (("north_south", north, south), ("east_west", east, west)):
            rgb = torch.cat((height, first, second), dim=1)
            self._writer.add_image(
                f"images/{name}_cardinal_{directions}",
                _make_logging_rgb_image_grid(rgb, max_images=max_images, upscale_factor=upscale_factor).cpu(),
                step_number,
            )

    @torch.no_grad()
    def _log_critic_extremes(self, step_data: ZnUpscalerStepData, step_number: int) -> None:
        populations = (
            ("real", step_data.real_patches, step_data.real_scores),
            ("fake", step_data.generated_patches, step_data.fake_scores),
        )
        for population, patches, scores in populations:
            scores = scores.reshape(patches.shape[0], -1).mean(dim=1)
            count = min(self._critic_extreme_patch_count, scores.numel())
            for extreme, largest in (("highest", True), ("lowest", False)):
                selected_scores, indices = scores.topk(count, largest=largest)
                self._writer.add_image(
                    f"images/critic_{population}_{extreme}",
                    make_scored_patch_grid(patches[indices], selected_scores),
                    step_number,
                )


def calculate_large_map_z0_noise_size(
        z_level: int,
        target_size: int,
        *,
        minimum_noise_size: int = Z0_MINIMUM_NOISE_SIZE,
) -> int:
    if z_level < 0 or target_size <= 16:
        raise ValueError(f"Expected non-negative z_level and target_size > 16, got {z_level}, {target_size}")
    return max(
        minimum_noise_size,
        math.ceil((target_size - 16) / (2 ** z_level) + 32),
    )


def calculate_large_map_input_size(remaining_upscalers: int, target_size: int) -> int:
    if remaining_upscalers < 0 or target_size <= 16:
        raise ValueError(
            f"Expected non-negative remaining_upscalers and target_size > 16, got "
            f"{remaining_upscalers}, {target_size}"
        )
    return math.ceil((target_size - 16) / (2 ** remaining_upscalers) + 16)


def sample_patches_from_regions(
        maps: torch.Tensor,
        *,
        rows: torch.Tensor,
        columns: torch.Tensor,
        region_size: int,
        patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if rows.shape != (maps.shape[0],) or columns.shape != (maps.shape[0],):
        raise ValueError("rows and columns must provide one output-space coordinate per map")
    valid_offsets = region_size - patch_size + 1
    if valid_offsets <= 0:
        raise ValueError(
            f"Cannot sample {patch_size}x{patch_size} patches from {region_size}x{region_size} regions"
        )
    output_rows = rows + torch.randint(valid_offsets, rows.shape, device=maps.device)
    output_columns = columns + torch.randint(valid_offsets, columns.shape, device=maps.device)
    batch_indices = torch.arange(maps.shape[0], device=maps.device)
    patches = _extract_patches(maps, batch_indices, output_rows, output_columns, patch_size)
    return patches, output_rows, output_columns


def _extract_patches(
        maps: torch.Tensor,
        batch_indices: torch.Tensor,
        rows: torch.Tensor,
        columns: torch.Tensor,
        patch_size: int,
) -> torch.Tensor:
    patch_offsets = torch.arange(patch_size, device=maps.device)
    patch_rows = rows[:, None, None, None] + patch_offsets[None, None, :, None]
    patch_columns = columns[:, None, None, None] + patch_offsets[None, None, None, :]
    channel_indices = torch.arange(maps.shape[1], device=maps.device)[None, :, None, None]
    return maps[
        batch_indices[:, None, None, None],
        channel_indices,
        patch_rows,
        patch_columns,
    ]


def _extract_refiner_noise(
        noise: torch.Tensor, rows: torch.Tensor, columns: torch.Tensor, patch_size: int,
) -> torch.Tensor:
    """Pack the patch's 2x2 noise and its surrounding samples into 3x3 groups."""
    parent_size = patch_size // 2
    window_size = 3 * parent_size
    start = (window_size - patch_size) // 2
    end = start + patch_size
    # Unpack before cropping so odd patch offsets retain the correct pixel phase.
    window = _extract_patches(
        F.pixel_shuffle(noise, 2), torch.arange(noise.shape[0], device=noise.device),
        rows - start, columns - start, window_size,
    ).clamp(-5.0, 5.0)
    core = F.pixel_unshuffle(window[..., start:end, start:end], 2)
    border = torch.cat((
        window[..., :start, :].flatten(1),
        window[..., start:end, :start].flatten(1),
        window[..., start:end, end:].flatten(1),
        window[..., end:, :].flatten(1),
    ), dim=1).reshape(noise.shape[0], 5, parent_size, parent_size)
    nw, ne, sw, se = core.unbind(dim=1)
    n, w, center, e, s = border.unbind(dim=1)
    return torch.stack((nw, n, ne, w, center, e, sw, s, se), dim=1)


def _display_height(normalized_height: torch.Tensor) -> torch.Tensor:
    height = denormalize_elevation(normalized_height)
    return torch.clamp(
        (height - DEFAULT_MIN_ELEV_M) / (DEFAULT_MAX_ELEV_M - DEFAULT_MIN_ELEV_M),
        0.0,
        1.0,
    )


def _make_logging_rgb_image_grid(
        images: torch.Tensor,
        *,
        max_images: int,
        upscale_factor: int,
) -> torch.Tensor:
    images = F.interpolate(images[:max_images].detach(), scale_factor=upscale_factor, mode="nearest")
    image_count, channels, height, width = images.shape
    column_count = math.ceil(image_count ** 0.5)
    row_count = math.ceil(image_count / column_count)
    padded_image_count = row_count * column_count
    if image_count < padded_image_count:
        empty_images = torch.zeros(
            padded_image_count - image_count,
            channels,
            height,
            width,
            dtype=images.dtype,
            device=images.device,
        )
        images = torch.cat((images, empty_images))

    buffer_size = 4
    images = F.pad(images, (0, buffer_size, 0, buffer_size))
    buffer_height, buffer_width = images.shape[-2:]
    grid = images.view(row_count, column_count, channels, buffer_height, buffer_width)
    grid = grid.permute(2, 0, 3, 1, 4).contiguous()
    return grid.view(channels, row_count * buffer_height, column_count * buffer_width)
