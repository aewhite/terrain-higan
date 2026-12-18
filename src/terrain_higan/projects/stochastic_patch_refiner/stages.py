"""Isolated GAN gradients, fixed previews, and durable periodic artifacts."""
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from terrain_higan.projects.stochastic_patch_refiner.export import save_generator
from terrain_higan.projects.stochastic_patch_refiner.models import ParentInputs, expand_parent
from terrain_higan.projects.stochastic_patch_refiner.visualization import comparison_images
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss
from terrain_higan.training.patch_losses import critic_loss_components, generator_adversarial_loss
from terrain_higan.visualization.grids import make_logging_image_grid


def critic_interpolation_loss(critic, normalize, real_si, fake_si, real_scores, fake_scores, conditioning,
                              *, weights=None, batch_size=None):
    with torch.no_grad():
        indices = (fake_scores < real_scores).flatten().nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            return real_scores.new_zeros(())
        baseline = fake_scores[indices]
        fraction = torch.rand_like(baseline)
        fake = fake_si[indices]
        # A linear offset in SI units preserves every 2x2 block mean.
        offset = fraction[:, :, None, None] * (real_si[indices] - fake)
        neighbors = normalize(torch.cat((fake + offset, fake - offset)))
        paired_conditioning = tuple(value[indices] for value in conditioning)
        neighbor_conditioning = tuple(torch.cat((value, value)) for value in paired_conditioning)
    toward, away = critic(neighbors, *neighbor_conditioning).chunk(2)
    penalties = 0.5 * (F.relu(baseline - toward) + F.relu(away - baseline))
    if weights is None:
        return penalties.mean()
    return (penalties.mean(dim=1) * weights[indices].detach()).sum() / batch_size


@dataclass
class StepData:
    candidate_patches: torch.Tensor = field(init=False)
    real_patches: torch.Tensor = field(init=False)
    parent_inputs: ParentInputs = field(init=False)
    generated: torch.Tensor = field(init=False)
    real_residual: torch.Tensor = field(init=False)
    fake_residual: torch.Tensor = field(init=False)
    residual_block_means: torch.Tensor = field(init=False)
    real_scores: torch.Tensor = field(init=False)
    fake_scores: torch.Tensor = field(init=False)
    real_probe_scores: torch.Tensor | None = None
    generated_probe_scores: torch.Tensor | None = None
    metrics: dict = field(default_factory=dict)


class TrainStage:
    def __init__(self, generator, critic, probes, generator_optimizer, critic_optimizer, config):
        self.generator, self.critic, self.probes = generator, critic, probes
        self.gopt, self.copt, self.config = generator_optimizer, critic_optimizer, config
        self.gparams, self.cparams = tuple(generator.parameters()), tuple(critic.parameters())

    def _critic_interpolation_loss(self, real_si_residual, fake_si_residual, real_scores, fake_scores, conditioning):
        return critic_interpolation_loss(self.critic, self.generator.normalize_si_residual,
                                         real_si_residual, fake_si_residual, real_scores, fake_scores, conditioning)

    def run(self, context):
        data = context.step_data
        parent = data.parent_inputs
        noise = torch.randn(len(parent.patch), *self.generator.noise_shape, device=parent.patch.device)
        generated, fake_si_residual, block_means = self.generator.forward_prepared(
            parent, noise, return_linear_residual=True,
        )
        real_si_residual = ((data.real_patches - expand_parent(parent.patch)) / parent.std).to(fake_si_residual)
        real_residual = self.generator.normalize_si_residual(real_si_residual)
        fake_residual = self.generator.normalize_si_residual(fake_si_residual)
        residuals = torch.cat((real_residual, fake_residual))
        conditioning = tuple(value.to(residuals) for value in (parent.normalized, parent.mean, parent.log_std))
        real_scores, fake_scores = self.critic(
            residuals, *(torch.cat((value, value)) for value in conditioning),
        ).chunk(2)
        adversarial, center, l1 = critic_loss_components(real_scores, fake_scores)
        critic_loss = (adversarial + self.config.critic_center_loss_weight * center
                       + self.config.critic_l1_loss_weight * l1)
        generator_adversarial = generator_adversarial_loss(fake_scores)
        hyperplane = generator_adversarial.new_zeros(())
        if self.probes is not None:
            self.probes.refresh()
            real_probes, generated_probes = self.probes(residuals).chunk(2)
            hyperplane = sorted_hyperplane_loss(generated_probes, real_probes)
            data.real_probe_scores, data.generated_probe_scores = real_probes.detach(), generated_probes.detach()
        parent_mean_loss = block_means.square().mean()
        generator_loss = (generator_adversarial + self.config.hyperplane_loss_weight * hyperplane
                          + self.config.parent_mean_loss_weight * parent_mean_loss)
        interpolation = critic_loss.new_zeros(())
        if self.config.critic_interpolation_loss_weight:
            interpolation = self._critic_interpolation_loss(
                real_si_residual, fake_si_residual, real_scores, fake_scores, conditioning,
            )
            critic_loss = critic_loss + self.config.critic_interpolation_loss_weight * interpolation
        # Select gradients explicitly: neither optimizer receives the other's loss.
        self.gopt.zero_grad(set_to_none=True)
        self.copt.zero_grad(set_to_none=True)
        ggrads = torch.autograd.grad(generator_loss, self.gparams, retain_graph=True)
        cgrads = torch.autograd.grad(critic_loss, self.cparams)
        assign_gradients(self.gparams, ggrads)
        assign_gradients(self.cparams, cgrads)
        self.gopt.step()
        self.copt.step()
        self.gopt.zero_grad(set_to_none=True)
        self.copt.zero_grad(set_to_none=True)
        data.generated = generated.detach()
        data.real_residual, data.fake_residual = residuals.detach().chunk(2)
        data.residual_block_means = block_means.detach()
        data.real_scores, data.fake_scores = real_scores.detach(), fake_scores.detach()
        data.metrics = {name: value.detach() for name, value in (
            ("loss/generator", generator_loss), ("loss/generator_adversarial", generator_adversarial),
            ("loss/generator_hyperplane", hyperplane),
            ("loss/generator_parent_mean", parent_mean_loss),
            ("loss/critic", critic_loss),
            ("loss/critic_adversarial", adversarial), ("loss/critic_center", center), ("loss/critic_l1", l1),
            ("loss/critic_interpolation", interpolation),
            ("preservation/parent_max_error", (F.avg_pool2d(generated, 2) - parent.patch).abs().max()),
        )}


class LogStage:
    def __init__(self, config, generator, critic, writer, normalization):
        self.config, self.generator, self.critic, self.writer = config, generator, critic, writer
        self.normalization = normalization
        self.preview = None

    @torch.no_grad()
    def run(self, context):
        data, step = context.step_data, context.step_number
        parent = data.parent_inputs
        if self.preview is None:
            count = min(self.config.preview_count, len(parent.patch))
            rng = torch.Generator(device=parent.patch.device).manual_seed(self.config.seed + 1)
            noises = [torch.randn(count, *self.generator.noise_shape, device=parent.patch.device, generator=rng)
                      for _ in range(2)]
            fixed_parent = ParentInputs(*(value[:count].clone() for value in parent))
            self.preview = (fixed_parent, data.real_patches[:count].clone(), *noises)
        if step % self.config.log_every_steps == 0:
            for name, value in data.metrics.items():
                self.writer.add_scalar(name, value.item(), step)
            for name, value in (("residuals/real_asinh", data.real_residual),
                                ("residuals/generated_asinh", data.fake_residual),
                                ("residuals/block_means_before", data.residual_block_means),
                                ("scores/real", data.real_scores), ("scores/generated", data.fake_scores),
                                ("elevations/means", parent.mean),
                                ("elevations/log_std", parent.log_std)):
                self.writer.add_histogram(name, value, step)
        if step % self.config.image_every_steps == 0:
            if data.real_probe_scores is not None:
                for index in range(data.real_probe_scores.shape[1]):
                    self.writer.add_histogram(f"probes/{index}/real", data.real_probe_scores[:, index], step)
                    self.writer.add_histogram(f"probes/{index}/generated", data.generated_probe_scores[:, index], step)
            fixed_parent, real, noise_a, noise_b = self.preview
            first, first_residual, _ = self.generator.forward_prepared(fixed_parent, noise_a)
            second, second_residual, _ = self.generator.forward_prepared(fixed_parent, noise_b)
            base = expand_parent(fixed_parent.patch)
            real_si_residual = (real - base) / fixed_parent.std
            real_residual = self.generator.normalize_si_residual(real_si_residual.to(first_residual))
            structure = fixed_parent.normalized.to(first_residual)
            mean = fixed_parent.mean.to(first_residual)
            log_std = fixed_parent.log_std.to(first_residual)
            scores = torch.cat([self.critic(residual, structure, mean, log_std)
                                for residual in (real_residual, first_residual, second_residual)], dim=1)
            self.writer.add_scalar("diversity/fixed_parent_rms", (first - second).square().mean().sqrt().item(), step)
            for name, value in (("parent", base), ("real", real),
                                ("generated_a", first), ("generated_b", second)):
                self.writer.add_image(f"images/{name}", make_logging_image_grid(value, self.config.preview_count), step)
            for name, image in comparison_images(
                fixed_parent.patch, real, first, second,
                normalization=self.normalization, parent_std=fixed_parent.std, critic_scores=scores,
            ).items():
                self.writer.add_image(f"images/{name}", image, step)
            self.writer.flush()


class CheckpointStage:
    def __init__(self, config, generator, critic, generator_optimizer, critic_optimizer, normalization):
        self.config, self.generator, self.critic = config, generator, critic
        self.gopt, self.copt, self.normalization = generator_optimizer, critic_optimizer, normalization

    def run(self, context):
        step = context.step_number
        if step % self.config.checkpoint_every_steps and step != self.config.num_steps:
            return
        save_generator(self.generator, self.config.model_run_dir / "generator.pt", normalization=self.normalization)
        path = self.config.model_run_dir / "training_state.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(dict(
            step=step, critic=_checkpoint_state(self.critic), generator=self.generator.state_dict(),
            generator_optimizer=self.gopt.state_dict(), critic_optimizer=_checkpoint_state(self.copt),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.config.device) if torch.device(self.config.device).type == "cuda" else None,
        ), temporary)
        temporary.replace(path)


def _checkpoint_state(value):
    if isinstance(value, dict):
        return {name: item.state_dict() for name, item in value.items()}
    return value.state_dict()
