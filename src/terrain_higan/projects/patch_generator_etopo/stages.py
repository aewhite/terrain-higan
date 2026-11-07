"""Implement the project-specific stages used by the shared training loop.

Stages construct physical or synthetic targets, select elevation-balanced
patches, pair their means with generated samples, optimize the critic and
generator, and record diagnostics and periodic generator checkpoints.
"""

from terrain_higan.dataset_stats import TERRAIN_STATS, load_elevation_normalization

from dataclasses import dataclass, field

import torch

from terrain_higan.training.patch_losses import critic_center_loss, critic_loss_components, generator_adversarial_loss
from terrain_higan.etopo.normalization import SYNTHETIC_STD_SCALES, scale_patch_deviations
from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.export import save_generator_checkpoint
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes, sorted_hyperplane_loss
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic, PatchGenerator
from terrain_higan.projects.patch_generator_etopo.visualization import make_mean_delta_image_grid
from terrain_higan.training.training_loop import TrainingContext
from terrain_higan.training.loss_trend import LossTrendStage
from terrain_higan.training.real_patches import random_rotate_and_flip


@dataclass
class PatchGeneratorStepData:
    candidate_patches: torch.Tensor = field(init=False)
    real_patches: torch.Tensor = field(init=False)
    target_elevation: torch.Tensor = field(init=False)
    real_normalized: torch.Tensor = field(init=False)
    generated_patches: torch.Tensor = field(init=False)
    generated_normalized: torch.Tensor = field(init=False)
    generated_drift: torch.Tensor = field(init=False)
    real_probe_scores: torch.Tensor = field(init=False)
    generated_probe_scores: torch.Tensor = field(init=False)
    real_scores: torch.Tensor = field(init=False)
    fake_scores: torch.Tensor = field(init=False)
    critic_loss: torch.Tensor = field(init=False)
    critic_adversarial_loss: torch.Tensor = field(init=False)
    critic_center_loss: torch.Tensor = field(init=False)
    critic_l1_loss: torch.Tensor = field(init=False)
    generator_adversarial_loss: torch.Tensor = field(init=False)
    hyperplane_loss: torch.Tensor = field(init=False)
    drift_loss: torch.Tensor = field(init=False)
    clip_range_loss: torch.Tensor = field(init=False)
    generator_loss: torch.Tensor = field(init=False)


def real_targets(patches: torch.Tensor, z_level: int) -> torch.Tensor:
    """Construct synthetic targets directly from z10; preserve their means."""
    if z_level > 10:
        return scale_patch_deviations(patches, SYNTHETIC_STD_SCALES[z_level - 11])
    return patches


def patch_drift_loss(drift: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    """Penalize each removed mean in zoom-scaled elevation units."""
    return (drift / divisor).square().mean()


class SelectPatchesStage:
    def __init__(self, config: PatchGeneratorConfig, patch_mean_pdf: torch.Tensor) -> None:
        self.config = config
        self.pdf = patch_mean_pdf

    def run(self, context: TrainingContext[PatchGeneratorStepData]) -> None:
        data = context.step_data
        candidates = real_targets(data.candidate_patches, self.config.z_level)
        indices = select_pdf_weighted_patches(
            candidates, self.pdf, sample_count=self.config.patches_per_batch,
            central_fraction=self.config.inverse_pdf_weight_central_fraction,
            cap_stddevs=self.config.inverse_pdf_weight_cap_stddevs,
        )
        data.real_patches = random_rotate_and_flip(candidates[indices])
        data.target_elevation = data.real_patches.mean(dim=(2, 3))


class PatchGeneratorLossTrendStage(LossTrendStage):
    """Continue if critic or generator adversarial loss improves."""

    def __init__(self, lookback_steps: int = 10_000, *, minimum_steps: int = 50_000) -> None:
        super().__init__(
            lookback_steps, minimum_steps=minimum_steps, maximize=("critic_loss",),
            minimize=("generator_adversarial_loss",),
        )


class TrainStage:
    def __init__(
        self, generator: PatchGenerator, critic: PatchCritic, probes: PatchHyperplanes,
        generator_optimizer: torch.optim.Optimizer, critic_optimizer: torch.optim.Optimizer,
        hyperplane_loss_weight: float, drift_loss_weight: float = 1.0,
        critic_center_loss_weight: float = 0.001, critic_l1_loss_weight: float = 1e-5,
    ) -> None:
        self.generator, self.critic, self.probes = generator, critic, probes
        self.generator_optimizer, self.critic_optimizer = generator_optimizer, critic_optimizer
        self.hyperplane_loss_weight = hyperplane_loss_weight
        self.drift_loss_weight = drift_loss_weight
        self.critic_center_loss_weight = critic_center_loss_weight
        self.critic_l1_loss_weight = critic_l1_loss_weight

    def run(self, context: TrainingContext[PatchGeneratorStepData]) -> None:
        data = context.step_data
        noise = torch.randn(len(data.real_patches), *self.generator.noise_shape, device=data.real_patches.device)
        generated, normalized, drift = self.generator(noise, data.target_elevation)
        real_normalized = self.probes.normalize(data.real_patches)
        self.critic_optimizer.zero_grad(set_to_none=True)
        real_scores, fake_scores = self.critic(
            torch.cat((real_normalized, normalized.detach())),
            torch.cat((data.target_elevation, data.target_elevation)),
        ).chunk(2)
        critic_adversarial_loss, centering_loss, l1_loss = critic_loss_components(real_scores, fake_scores)
        critic_loss = (critic_adversarial_loss + self.critic_center_loss_weight * centering_loss
                       + self.critic_l1_loss_weight * l1_loss)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=True)

        # Freeze critic weights while retaining gradients to generated patches.
        critic_training = self.critic.training
        self.critic.requires_grad_(False)
        self.critic.eval()
        try:
            self.generator_optimizer.zero_grad(set_to_none=True)
            generator_scores = self.critic(normalized, data.target_elevation)
            adversarial_loss = generator_adversarial_loss(generator_scores)
            self.probes.refresh(real_normalized)
            generated_probes = self.probes(normalized)
            real_probes = self.probes(real_normalized).detach()
            probe_loss = sorted_hyperplane_loss(generated_probes, real_probes)
            drift_loss = patch_drift_loss(drift, self.generator.patch_deviation_divisor)
            generator_loss = (adversarial_loss + self.hyperplane_loss_weight * probe_loss
                              + self.drift_loss_weight * drift_loss)
            clip_range_loss = self.generator.clip_range_loss(data.real_patches)
            generator_loss = generator_loss + clip_range_loss
            generator_loss.backward()
            self.generator_optimizer.step()
        finally:
            self.critic.requires_grad_(True)
            self.critic.train(critic_training)

        for name, value in (
            ("generated_patches", generated), ("generated_normalized", normalized),
            ("generated_drift", drift), ("drift_loss", drift_loss),
            ("real_normalized", real_normalized), ("real_probe_scores", real_probes),
            ("generated_probe_scores", generated_probes), ("real_scores", real_scores),
            ("fake_scores", fake_scores), ("critic_loss", critic_loss),
            ("critic_adversarial_loss", critic_adversarial_loss), ("critic_center_loss", centering_loss),
            ("critic_l1_loss", l1_loss),
            ("generator_adversarial_loss", adversarial_loss), ("hyperplane_loss", probe_loss),
            ("clip_range_loss", clip_range_loss), ("generator_loss", generator_loss),
        ):
            setattr(data, name, value.detach())


class LogStage:
    def __init__(
        self, config: PatchGeneratorConfig, generator: PatchGenerator, writer, patch_mean_pdf: torch.Tensor,
    ) -> None:
        self.config, self.generator, self.writer = config, generator, writer
        device = next(generator.parameters()).device
        rng = torch.Generator(device="cpu").manual_seed(config.seed)
        count = config.preview_elevation_count
        self.fixed_noise = torch.randn(4, *generator.noise_shape, generator=rng).repeat(count, 1, 1, 1).to(device)
        # Interior, equally spaced points in this level's exported mean-PDF
        # range. The PDF grid includes KDE padding, not exact empirical extrema.
        elevations = torch.linspace(
            patch_mean_pdf[0, 0], patch_mean_pdf[0, -1], count + 2, device=device,
        )[1:-1]
        self.fixed_elevations = elevations.repeat_interleave(4).reshape(-1, 1)

    def _log_patch_images(
        self, name: str, patches: torch.Tensor, step: int, *, max_images: int = 16, n_cols: int | None = None,
    ) -> None:
        from terrain_higan.visualization import create_image_grid

        self.writer.add_image(
            f"images/{name}",
            create_image_grid(patches.detach(), n_images=min(len(patches), max_images), n_cols=n_cols), step,
        )
        self.writer.add_image(
            f"images/{name}_mean_and_delta",
            make_mean_delta_image_grid(patches, self.generator.patch_deviation_divisor,
                                       max_images=max_images, n_cols=n_cols), step,
        )

    def run(self, context: TrainingContext[PatchGeneratorStepData]) -> None:
        step, data = context.step_number, context.step_data
        if step % self.config.log_every_steps == 0:
            for tag, name in (("critic", "critic_loss"), ("generator", "generator_loss"),
                              ("critic_adversarial", "critic_adversarial_loss"),
                              ("critic_center", "critic_center_loss"),
                              ("critic_l1", "critic_l1_loss"),
                              ("generator_adversarial", "generator_adversarial_loss"),
                              ("hyperplane_loss", "hyperplane_loss"), ("drift", "drift_loss"), ("clip_range", "clip_range_loss")):
                self.writer.add_scalar(f"loss/{tag}", getattr(data, name).item(), step)
            drift_rms = data.generated_drift.square().mean().sqrt()
            self.writer.add_scalar("drift/rms", drift_rms.item(), step)
            self.writer.add_scalar("drift/rms_meters", (drift_rms * load_elevation_normalization().std_m).item(), step)
            self.writer.add_histogram("elevations/selected_means", data.target_elevation, step)
            self.writer.add_histogram("scores/critic_real", data.real_scores, step)
            self.writer.add_histogram("scores/critic_fake", data.fake_scores, step)
            for index in range(data.real_probe_scores.shape[1]):
                self.writer.add_histogram(f"probes/{index}/real", data.real_probe_scores[:, index], step)
                self.writer.add_histogram(f"probes/{index}/generated", data.generated_probe_scores[:, index], step)
        if step % self.config.image_every_steps == 0:
            for name in ("real_patches", "generated_patches"):
                self._log_patch_images(name, getattr(data, name), step)
            with torch.inference_mode():
                self.generator.eval()
                fixed, _, _ = self.generator(self.fixed_noise, self.fixed_elevations)
                self.generator.train()
            self._log_patch_images("fixed_noise_and_elevations", fixed, step, max_images=len(fixed), n_cols=4)
        if step % self.config.checkpoint_every_steps == 0:
            save_generator_checkpoint(self.generator, self.config.model_run_dir / "generator.pt", z_level=self.config.z_level)
