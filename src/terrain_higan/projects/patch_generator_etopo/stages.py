"""Implement the project-specific stages used by the shared training loop.

Stages select physical targets, select elevation-balanced
patches, pair their means with generated samples, optimize the critic and
generator, and record diagnostics and periodic generator checkpoints.
"""

from dataclasses import asdict, dataclass, field

import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.training.patch_losses import critic_center_loss, critic_loss_components, generator_adversarial_loss
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig, synthetic_target_elevation_range_m
from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator, save_generator_checkpoint
from terrain_higan.projects.patch_generator_etopo.scalar_parameters import save_scalar_parameters
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes, sorted_hyperplane_loss
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic, PatchGenerator, normalize_patch
from terrain_higan.projects.patch_generator_etopo.visualization import make_normalized_patch_figure
from terrain_higan.projects.stochastic_patch_refiner.export import load_generator as load_refiner
from terrain_higan.projects.stochastic_patch_refiner.models import frozen_refinement
from terrain_higan.training.training_loop import TrainingContext
from terrain_higan.training.loss_trend import LossTrendStage
from terrain_higan.training.real_patches import random_crops, random_rotate_and_flip


REFERENCE_BATCH_SIZE = 256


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
    generator_loss: torch.Tensor = field(init=False)


def patch_drift_loss(drift: torch.Tensor) -> torch.Tensor:
    """Penalize each removed mean in shared elevation units."""
    return drift.square().mean()


class SelectPatchesStage:
    def __init__(self, config: PatchGeneratorConfig, patch_mean_pdf: torch.Tensor) -> None:
        self.config = config
        self.pdf = patch_mean_pdf

    def run(self, context: TrainingContext[PatchGeneratorStepData]) -> None:
        data = context.step_data
        candidates = data.candidate_patches
        indices = select_pdf_weighted_patches(
            candidates, self.pdf, sample_count=self.config.patches_per_batch,
            central_fraction=self.config.inverse_pdf_weight_central_fraction,
            cap_stddevs=self.config.inverse_pdf_weight_cap_stddevs,
        )
        data.real_patches = random_rotate_and_flip(candidates[indices])
        data.target_elevation = data.real_patches.mean(dim=(2, 3))


class GenerateReferencePatchesStage:
    """Build z11+ reference patches from the previous level and the frozen z10 refiner."""

    def __init__(self, config: PatchGeneratorConfig, device: torch.device) -> None:
        path = config.predecessor_checkpoint
        self.predecessor = load_patch_generator(path, device=device, expected_z_level=config.z_level - 1)
        self.predecessor.requires_grad_(False)
        minimum_m, maximum_m = synthetic_target_elevation_range_m(config.z_level)
        self.target_range = (normalize_elevation(minimum_m), normalize_elevation(maximum_m))
        self.refiner = load_refiner(
            config.refiner_path, device=device, expected_normalization=asdict(load_elevation_normalization()),
        )
        self.count = config.patches_per_batch
        self.device = device

    def run(self, context: TrainingContext[PatchGeneratorStepData]) -> None:
        references = []
        # Bound frozen-model activation memory independently of the training batch size.
        with torch.inference_mode():
            for start in range(0, self.count, REFERENCE_BATCH_SIZE):
                count = min(REFERENCE_BATCH_SIZE, self.count - start)
                targets = torch.empty(count, 1, device=self.device).uniform_(*self.target_range)
                noise = torch.randn(count, *self.predecessor.noise_shape, device=self.device)
                patches = self.predecessor(noise, targets)
                crops, _, _ = random_crops(patches, 5)
                references.append(frozen_refinement(self.refiner, crops))
        data = context.step_data
        # Concatenating outside inference mode supplies ordinary tensors to the critic.
        data.real_patches = random_rotate_and_flip(torch.cat(references))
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
        self, generator: PatchGenerator, critic: PatchCritic, probes: RandomHyperplanes,
        generator_optimizer: torch.optim.Optimizer, critic_optimizer: torch.optim.Optimizer,
        hyperplane_loss_weight: float, drift_loss_weight: float = 1.0,
        critic_center_loss_weight: float = 0.001, critic_l1_loss_weight: float = 1e-5,
    ) -> None:
        self.generator, self.critic, self.probes = generator, critic, probes
        self.generator_parameters = tuple(generator.parameters())
        self.critic_parameters = tuple(critic.parameters())
        self.generator_optimizer, self.critic_optimizer = generator_optimizer, critic_optimizer
        self.hyperplane_loss_weight = hyperplane_loss_weight
        self.drift_loss_weight = drift_loss_weight
        self.critic_center_loss_weight = critic_center_loss_weight
        self.critic_l1_loss_weight = critic_l1_loss_weight

    def run(self, context: TrainingContext[PatchGeneratorStepData]) -> None:
        data = context.step_data
        noise = torch.randn(len(data.real_patches), *self.generator.noise_shape, device=data.real_patches.device)
        generated, generated_asinh, drift, _, _, generated_mean, generated_log_std = self.generator(
            noise, data.target_elevation,
        )
        real_asinh, real_mean, real_log_std = normalize_patch(data.real_patches)
        self.critic_optimizer.zero_grad(set_to_none=True)
        real_scores, fake_scores = self.critic(
            torch.cat((real_asinh, generated_asinh)),
            torch.cat((real_mean, generated_mean)),
            torch.cat((real_log_std, generated_log_std)),
        ).chunk(2)
        critic_adversarial_loss, centering_loss, l1_loss = critic_loss_components(real_scores, fake_scores)
        critic_loss = (critic_adversarial_loss + self.critic_center_loss_weight * centering_loss
                       + self.critic_l1_loss_weight * l1_loss)
        self.generator_optimizer.zero_grad(set_to_none=True)
        adversarial_loss = generator_adversarial_loss(fake_scores)
        self.probes.refresh()
        generated_probes = self.probes(generated_asinh)
        real_probes = self.probes(real_asinh).detach()
        probe_loss = sorted_hyperplane_loss(generated_probes, real_probes)
        drift_loss = patch_drift_loss(drift)
        generator_loss = (adversarial_loss + self.hyperplane_loss_weight * probe_loss
                          + self.drift_loss_weight * drift_loss)

        # Select each model's gradients from the shared forward before either update.
        generator_gradients = torch.autograd.grad(generator_loss, self.generator_parameters, retain_graph=True)
        critic_gradients = torch.autograd.grad(critic_loss, self.critic_parameters)
        assign_gradients(self.generator_parameters, generator_gradients)
        assign_gradients(self.critic_parameters, critic_gradients)
        self.generator_optimizer.step()
        self.critic_optimizer.step()
        self.generator_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)

        for name, value in (
            ("generated_patches", generated), ("generated_normalized", generated_asinh),
            ("generated_drift", drift), ("drift_loss", drift_loss),
            ("real_normalized", real_asinh), ("real_probe_scores", real_probes),
            ("generated_probe_scores", generated_probes), ("real_scores", real_scores),
            ("fake_scores", fake_scores), ("critic_loss", critic_loss),
            ("critic_adversarial_loss", critic_adversarial_loss), ("critic_center_loss", centering_loss),
            ("critic_l1_loss", l1_loss),
            ("generator_adversarial_loss", adversarial_loss), ("hyperplane_loss", probe_loss),
            ("generator_loss", generator_loss),
        ):
            setattr(data, name, value.detach())


class LogStage:
    def __init__(
        self, config: PatchGeneratorConfig, generator: PatchGenerator, writer,
        preview_elevation_range: tuple[float, float],
    ) -> None:
        self.config, self.generator, self.writer = config, generator, writer
        device = next(generator.parameters()).device
        rng = torch.Generator(device="cpu").manual_seed(config.seed)
        count = config.preview_elevation_count
        self.fixed_noise = torch.randn(4, *generator.noise_shape, generator=rng).repeat(count, 1, 1, 1).to(device)
        elevations = torch.linspace(*preview_elevation_range, count + 2, device=device)[1:-1]
        self.fixed_elevations = elevations.repeat_interleave(4).reshape(-1, 1)

    def _log_patch_images(
        self, name: str, patches: torch.Tensor, step: int, *, max_images: int = 16, n_cols: int | None = None,
    ) -> None:
        self.writer.add_figure(
            f"images/{name}",
            make_normalized_patch_figure(patches, max_images=max_images, n_cols=n_cols),
            step, close=True,
        )

    def run(self, context: TrainingContext[PatchGeneratorStepData]) -> None:
        step, data = context.step_number, context.step_data
        if step % self.config.log_every_steps == 0:
            for tag, name in (("critic", "critic_loss"), ("generator", "generator_loss"),
                              ("critic_adversarial", "critic_adversarial_loss"),
                              ("critic_center", "critic_center_loss"),
                              ("critic_l1", "critic_l1_loss"),
                              ("generator_adversarial", "generator_adversarial_loss"),
                              ("hyperplane_loss", "hyperplane_loss"), ("drift", "drift_loss")):
                self.writer.add_scalar(f"loss/{tag}", getattr(data, name).item(), step)
            for name, parameter in self.generator.output_response.named_parameters():
                self.writer.add_scalar(f"output_response/{name}", parameter.item(), step)
            self.writer.add_scalar("normalization/real_std", data.real_normalized.std(correction=0).item(), step)
            self.writer.add_scalar("normalization/generated_std", data.generated_normalized.std(correction=0).item(), step)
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
                fixed = self.generator(self.fixed_noise, self.fixed_elevations)
                self.generator.train()
            self._log_patch_images("fixed_noise_and_elevations", fixed, step, max_images=len(fixed), n_cols=4)
        if step % self.config.checkpoint_every_steps == 0:
            save_generator_checkpoint(self.generator, self.config.model_run_dir / "generator.pt", z_level=self.config.z_level)
            save_scalar_parameters(self.generator, self.config.scalar_cache_path)
