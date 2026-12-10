from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.training.patch_hyperplanes import PatchHyperplanes, sorted_hyperplane_loss
from terrain_higan.training.patch_losses import critic_loss_components, generator_adversarial_loss
from terrain_higan.training.checkpoints import BestWeightsCheckpoint
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.constants import DEFAULT_HYPERPLANE_LOSS_WEIGHT
from terrain_higan.training.loss_trend import LossTrendStage
from terrain_higan.training import TrainingContext
from terrain_higan.visualization.grids import make_logging_image_grid


@dataclass
class Z0GeneratorStepData:
    """Unweighted ETOPO candidates and PDF-selected training patches in z0 units."""

    candidate_patches: torch.Tensor | None = None
    real_patches: torch.Tensor | None = None
    generated_norm_field: torch.Tensor | None = None
    generated_norm_patches: torch.Tensor | None = None
    real_scores: torch.Tensor | None = None
    fake_scores: torch.Tensor | None = None
    real_probe_scores: torch.Tensor | None = None
    generated_probe_scores: torch.Tensor | None = None
    generator_adversarial_loss: torch.Tensor | None = None
    generator_elevation_loss: torch.Tensor | None = None
    generator_hyperplane_loss: torch.Tensor | None = None
    generator_loss: torch.Tensor | None = None
    discriminator_adversarial_loss: torch.Tensor | None = None
    discriminator_output_mean_loss: torch.Tensor | None = None
    discriminator_l1_loss: torch.Tensor | None = None
    discriminator_loss: torch.Tensor | None = None
    critic_interpolation_loss: torch.Tensor | None = None


def _extract_patches(field: torch.Tensor, patch_size: int, stride: int = 1) -> torch.Tensor:
    unfolded = F.unfold(field, kernel_size=patch_size, stride=stride)
    return unfolded.transpose(1, 2).reshape(-1, 1, patch_size, patch_size)


class Z0GeneratorLossTrendStage(LossTrendStage):
    """Continue while critic, generator adversarial, or elevation loss improves."""

    def __init__(
        self, lookback_steps: int = 10_000, *, minimum_steps: int = 20_000,
        elevation_min_improvement_percent: float = 1.0,
    ) -> None:
        if not 0 <= elevation_min_improvement_percent <= 100:
            raise ValueError("elevation_min_improvement_percent must be in [0, 100]")
        self._elevation_min_improvement_fraction = elevation_min_improvement_percent / 100
        super().__init__(
            lookback_steps, minimum_steps=minimum_steps, maximize=("discriminator_loss",),
            minimize=("generator_adversarial_loss", "generator_elevation_loss"),
        )

    def _is_improving(self, name: str, direction: int, current: float, previous: float) -> bool:
        if name == "generator_elevation_loss":
            return current < previous and current <= previous * (1 - self._elevation_min_improvement_fraction)
        return super()._is_improving(name, direction, current, previous)


class GANTrainStage:
    def __init__(
        self, *, generator: torch.nn.Module, discriminator: torch.nn.Module,
        generator_optimizer: torch.optim.Optimizer, discriminator_optimizer: torch.optim.Optimizer,
        probes: PatchHyperplanes, noise_size: int, patch_size: int,
        generator_adversarial_loss_weight: float, generator_elevation_loss_weight: float,
        generator_hyperplane_loss_weight: float = DEFAULT_HYPERPLANE_LOSS_WEIGHT, critic_center_loss_weight: float = 0.001,
        critic_l1_loss_weight: float = 1e-5, critic_interpolation_loss_weight: float = 0.0,
        generated_images_per_batch: int = 1, device: torch.device,
        checkpoint: BestWeightsCheckpoint | None = None,
    ) -> None:
        self._checkpoint = checkpoint
        self._generator, self._discriminator = generator, discriminator
        self._generator_parameters = tuple(generator.parameters())
        self._discriminator_parameters = tuple(discriminator.parameters())
        self._generator_optimizer, self._discriminator_optimizer = generator_optimizer, discriminator_optimizer
        self._probes = probes
        self._noise_size, self._patch_size = noise_size, patch_size
        self._generated_images_per_batch = generated_images_per_batch
        self._generator_adversarial_loss_weight = generator_adversarial_loss_weight
        self._generator_elevation_loss_weight = generator_elevation_loss_weight
        self._generator_hyperplane_loss_weight = generator_hyperplane_loss_weight
        self._critic_center_loss_weight, self._critic_l1_loss_weight = critic_center_loss_weight, critic_l1_loss_weight
        self._critic_interpolation_loss_weight = critic_interpolation_loss_weight
        self._device = device

    def _nearest_real_interpolation_loss(
        self, patches: torch.Tensor, real: torch.Tensor,
        fake_scores: torch.Tensor, real_scores: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize critic score reversals along nearest-real patch directions."""
        with torch.no_grad():
            fake = patches.detach()
            indices = torch.cdist(fake.flatten(1), real.detach().flatten(1)).argmin(dim=1)
            baseline = fake_scores.detach().mean(dim=1)
            eligible = real_scores.detach().mean(dim=1)[indices] > baseline
            fraction = torch.rand_like(baseline)[:, None, None, None]
            offset = fraction * (real.detach()[indices] - fake)
            neighbors = torch.cat((fake + offset, fake - offset))
            means = neighbors.mean((2, 3))
            normalized = self._probes.normalize(neighbors)
        toward, away = self._discriminator(normalized, means).mean(dim=1).chunk(2)
        penalties = F.relu(baseline - toward) + F.relu(away - baseline)
        return 0.5 * (penalties * eligible).sum() / eligible.sum().clamp_min(1)

    def run(self, context: TrainingContext[Z0GeneratorStepData]) -> None:
        data = context.step_data
        real = data.real_patches
        candidates = data.candidate_patches
        if real is None or candidates is None:
            raise ValueError("GANTrainStage requires ETOPO candidates and PDF-selected real patches")
        field = self._generator(torch.randn(
            self._generated_images_per_batch, 1, self._noise_size, self._noise_size, device=self._device,
        ))
        patches = self._sample_field_patches(field, self._patch_size, real.shape[0])
        normalized = self._probes.normalize(patches)
        real_normalized = self._probes.normalize(real)
        # Mean is intentionally a critic feature and retains generator gradients.
        real_means, fake_means = real.mean((2, 3)), patches.mean((2, 3))
        self._discriminator_optimizer.zero_grad(set_to_none=True)
        real_scores, fake_scores = self._discriminator(
            torch.cat((real_normalized, normalized)),
            torch.cat((real_means, fake_means)),
        ).chunk(2)
        adversarial, center, l1 = critic_loss_components(real_scores, fake_scores)
        critic_loss = adversarial + self._critic_center_loss_weight * center + self._critic_l1_loss_weight * l1
        interpolation = critic_loss.new_zeros(())
        if self._critic_interpolation_loss_weight:
            interpolation = self._nearest_real_interpolation_loss(patches, real, fake_scores, real_scores)
            critic_loss = critic_loss + self._critic_interpolation_loss_weight * interpolation
        self._generator_optimizer.zero_grad(set_to_none=True)
        generator_adversarial = generator_adversarial_loss(fake_scores)
        self._probes.refresh(real_normalized)
        generated_probes = self._probes(normalized)
        real_probes = self._probes(real_normalized).detach()
        hyperplane = sorted_hyperplane_loss(generated_probes, real_probes)
        elevation = self._compute_elevation_loss(field, candidates, sample_size=real.numel())
        generator_loss = (
            self._generator_adversarial_loss_weight * generator_adversarial
            + self._generator_hyperplane_loss_weight * hyperplane
            + self._generator_elevation_loss_weight * elevation
        )
        if self._checkpoint is not None:
            self._checkpoint.consider(context.step_number, elevation)
        generator_gradients = torch.autograd.grad(generator_loss, self._generator_parameters, retain_graph=True)
        critic_gradients = torch.autograd.grad(critic_loss, self._discriminator_parameters)
        assign_gradients(self._generator_parameters, generator_gradients)
        assign_gradients(self._discriminator_parameters, critic_gradients)
        self._generator_optimizer.step()
        self._discriminator_optimizer.step()
        self._generator_optimizer.zero_grad(set_to_none=True)
        self._discriminator_optimizer.zero_grad(set_to_none=True)
        for name, value in (
            ("real_patches", real), ("generated_norm_field", field), ("generated_norm_patches", patches),
            ("real_scores", real_scores), ("fake_scores", fake_scores),
            ("real_probe_scores", real_probes), ("generated_probe_scores", generated_probes),
            ("generator_adversarial_loss", generator_adversarial), ("generator_elevation_loss", elevation),
            ("generator_hyperplane_loss", hyperplane), ("generator_loss", generator_loss),
            ("discriminator_adversarial_loss", adversarial), ("discriminator_output_mean_loss", center),
            ("discriminator_l1_loss", l1), ("discriminator_loss", critic_loss),
            ("critic_interpolation_loss", interpolation),
        ):
            setattr(data, name, value.detach())

    @staticmethod
    def _sample_patches(patches: torch.Tensor, sample_size: int) -> torch.Tensor:
        if patches.shape[0] < sample_size:
            raise ValueError(f"Need at least {sample_size} patches, got {patches.shape[0]}")
        return GANTrainStage._sample_values(patches, sample_size)

    @staticmethod
    def _sample_field_patches(field: torch.Tensor, patch_size: int, sample_size: int) -> torch.Tensor:
        """Draw equally from independent fields without overlapping output crops."""
        if sample_size % field.shape[0]:
            raise ValueError("Patch count must be divisible by the number of generated fields")
        candidates = _extract_patches(field, patch_size, stride=patch_size).reshape(
            field.shape[0], -1, 1, patch_size, patch_size,
        )
        per_field = sample_size // field.shape[0]
        return torch.cat([GANTrainStage._sample_patches(patches, per_field) for patches in candidates])

    @staticmethod
    def _compute_elevation_loss(
            generated_norm_field: torch.Tensor,
            candidate_patches: torch.Tensor,
            *, sample_size: int,
    ) -> torch.Tensor:
        real_values = candidate_patches.flatten()
        generated_values = generated_norm_field.flatten()
        sample_size = min(sample_size, real_values.numel(), generated_values.numel())
        if sample_size <= 0:
            raise ValueError("Need at least one real and generated elevation value for elevation loss")

        real_values = GANTrainStage._sample_values(real_values, sample_size)
        generated_values = GANTrainStage._sample_values(generated_values, sample_size)
        squared_distances = (generated_values.sort().values - real_values.sort().values).square()
        return squared_distances.mean() + squared_distances.std(unbiased=False)

    @staticmethod
    def _sample_values(values: torch.Tensor, sample_size: int) -> torch.Tensor:
        if values.shape[0] == sample_size:
            return values
        indices = torch.randperm(values.shape[0], device=values.device)[:sample_size]
        return values[indices]


class TensorBoardLogStage:
    def __init__(
            self,
            *,
            writer: SummaryWriter,
            patch_size: int,
            log_every_steps: int,
            image_every_steps: int,
    ) -> None:
        self._writer = writer
        self._patch_size = patch_size
        self._log_every_steps = log_every_steps
        self._image_every_steps = image_every_steps
        self._generator_losses: list[torch.Tensor] = []
        self._critic_losses: list[torch.Tensor] = []
        # Preview selection must not consume the training RNG stream.
        self._preview_rng = torch.Generator(device="cpu").manual_seed(0)

    def run(self, context: TrainingContext[Z0GeneratorStepData]) -> None:
        step_number = context.step_number
        step_data = context.step_data
        if step_data.generator_loss is not None:
            self._generator_losses.append(step_data.generator_loss.detach())
        if step_data.discriminator_loss is not None:
            self._critic_losses.append(step_data.discriminator_loss.detach())

        if step_number % self._log_every_steps == 0:
            self._log_scalars(context)
            self._log_histograms(context)
            self._writer.flush()

        if step_number % self._image_every_steps == 0:
            self._log_images(context)

    def _log_scalars(self, context: TrainingContext[Z0GeneratorStepData]) -> None:
        step_number = context.step_number
        step_data = context.step_data

        for tag, loss in (
                ("loss/generator", step_data.generator_loss),
                ("loss/generator_adversarial", step_data.generator_adversarial_loss),
                ("loss/generator_elevation", step_data.generator_elevation_loss),
                ("loss/generator_hyperplane", step_data.generator_hyperplane_loss),
                ("loss/critic_l1", step_data.discriminator_l1_loss),
                ("loss/critic_interpolation", step_data.critic_interpolation_loss),
                ("loss/critic", step_data.discriminator_loss),
                ("loss/critic_adversarial", step_data.discriminator_adversarial_loss),
                ("loss/critic_center", step_data.discriminator_output_mean_loss),

        ):
            if loss is not None:
                self._writer.add_scalar(tag, loss.item(), step_number)
        if step_data.real_scores is not None:
            self._writer.add_scalar("scores/critic_real_mean", step_data.real_scores.mean().item(), step_number)
        if step_data.fake_scores is not None:
            self._writer.add_scalar("scores/critic_fake_mean", step_data.fake_scores.mean().item(), step_number)

    def _log_histograms(self, context: TrainingContext[Z0GeneratorStepData]) -> None:
        step_number = context.step_number
        step_data = context.step_data

        for tag, values in (
                ("elevations/real", step_data.real_patches),
                ("elevations/generated", step_data.generated_norm_patches),
                ("scores/critic_real", step_data.real_scores),
                ("scores/critic_fake", step_data.fake_scores),
        ):
            if values is not None:
                self._writer.add_histogram(tag, values, step_number)
        for population, scores in (
                ("real", step_data.real_probe_scores),
                ("generated", step_data.generated_probe_scores),
        ):
            if scores is not None:
                for index in range(scores.shape[1]):
                    self._writer.add_histogram(f"probes/{index}/{population}", scores[:, index], step_number)
        if self._generator_losses:
            self._writer.add_histogram("loss/generator_histogram", torch.stack(self._generator_losses), step_number)
            self._generator_losses.clear()
        if self._critic_losses:
            self._writer.add_histogram("loss/critic_histogram", torch.stack(self._critic_losses), step_number)
            self._critic_losses.clear()

    def _log_images(self, context: TrainingContext[Z0GeneratorStepData]) -> None:
        step_number = context.step_number
        step_data = context.step_data

        generated_logging_patches = None
        if step_data.generated_norm_field is not None:
            generated_logging_patches = _extract_patches(
                step_data.generated_norm_field.detach(),
                self._patch_size,
                stride=self._patch_size,
            )

        for tag, images, max_images, upscale_factor in (
                ("images/real_patches", step_data.real_patches, 64, 24),
                ("images/generated_patches", generated_logging_patches, 64, 24),
                ("images/output_maps", step_data.generated_norm_field, 1, 4),
        ):
            if images is not None:
                if tag != "images/output_maps":
                    indices = torch.randperm(images.shape[0], generator=self._preview_rng)[:max_images]
                    images = images[indices.to(images.device)]
                self._writer.add_image(
                    tag,
                    make_logging_image_grid(
                        images,
                        max_images=max_images,
                        upscale_factor=upscale_factor,
                    ).cpu(),
                    step_number,
                )
