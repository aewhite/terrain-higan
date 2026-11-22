"""Isolated GAN gradients, fixed previews, and durable periodic artifacts."""
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from terrain_higan.models.patch_normalization import normalize_patch
from terrain_higan.projects.stochastic_patch_refiner.export import save_generator
from terrain_higan.projects.stochastic_patch_refiner.models import ParentInputs, expand_parent
from terrain_higan.projects.stochastic_patch_refiner.visualization import comparison_images
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss
from terrain_higan.training.patch_losses import critic_loss_components, generator_adversarial_loss
from terrain_higan.training.response_scalars import save_scalar_parameters, scalar_parameters
from terrain_higan.visualization.grids import make_logging_image_grid


@dataclass
class StepData:
    candidate_patches: torch.Tensor = field(init=False)
    real_patches: torch.Tensor = field(init=False)
    parent_inputs: ParentInputs = field(init=False)
    generated: torch.Tensor = field(init=False)
    real_asinh: torch.Tensor = field(init=False)
    fake_asinh: torch.Tensor = field(init=False)
    real_scores: torch.Tensor = field(init=False)
    fake_scores: torch.Tensor = field(init=False)
    real_probe_scores: torch.Tensor = field(init=False)
    generated_probe_scores: torch.Tensor = field(init=False)
    metrics: dict = field(default_factory=dict)


class TrainStage:
    def __init__(self, generator, critic, probes, generator_optimizer, critic_optimizer, config):
        self.generator, self.critic, self.probes = generator, critic, probes
        self.gopt, self.copt, self.config = generator_optimizer, critic_optimizer, config
        self.gparams, self.cparams = tuple(generator.parameters()), tuple(critic.parameters())

    def run(self, context):
        data = context.step_data
        parent = data.parent_inputs
        noise = torch.randn(len(parent.patch), *self.generator.noise_shape, device=parent.patch.device)
        generated, _ = self.generator.forward_prepared(parent, noise)
        candidates, means, log_stds = normalize_patch(torch.cat((data.real_patches, generated)))
        real_scores, fake_scores = self.critic(
            candidates, torch.cat((parent.normalized, parent.normalized)), means, log_stds,
            torch.cat((parent.mean, parent.mean)), torch.cat((parent.log_std, parent.log_std)),
        ).chunk(2)
        adversarial, center, l1 = critic_loss_components(real_scores, fake_scores)
        critic_loss = (adversarial + self.config.critic_center_loss_weight * center
                       + self.config.critic_l1_loss_weight * l1)
        generator_adversarial = generator_adversarial_loss(fake_scores)
        self.probes.refresh()
        real_probes, generated_probes = self.probes(candidates).chunk(2)
        hyperplane = sorted_hyperplane_loss(generated_probes, real_probes)
        generator_loss = generator_adversarial + self.config.hyperplane_loss_weight * hyperplane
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
        data.real_asinh, data.fake_asinh = candidates.detach().chunk(2)
        data.real_scores, data.fake_scores = real_scores.detach(), fake_scores.detach()
        data.real_probe_scores, data.generated_probe_scores = real_probes.detach(), generated_probes.detach()
        data.metrics = {name: value.detach() for name, value in (
            ("loss/generator", generator_loss), ("loss/generator_adversarial", generator_adversarial),
            ("loss/generator_hyperplane", hyperplane),
            ("loss/critic", critic_loss),
            ("loss/critic_adversarial", adversarial), ("loss/critic_center", center), ("loss/critic_l1", l1),
            ("preservation/parent_max_error", (F.avg_pool2d(generated, 2) - parent.patch).abs().max()),
        )}


class LogStage:
    def __init__(self, config, generator, writer, normalization):
        self.config, self.generator, self.writer = config, generator, writer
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
            for name, value in scalar_parameters(self.generator).items():
                self.writer.add_scalar(f"output_response/{name}", value.item(), step)
            for name, value in (("candidates/real_asinh", data.real_asinh),
                                ("candidates/generated_asinh", data.fake_asinh),
                                ("scores/real", data.real_scores), ("scores/generated", data.fake_scores),
                                ("elevations/means", parent.mean),
                                ("elevations/log_std", parent.log_std)):
                self.writer.add_histogram(name, value, step)
        if step % self.config.image_every_steps == 0:
            for index in range(data.real_probe_scores.shape[1]):
                self.writer.add_histogram(f"probes/{index}/real", data.real_probe_scores[:, index], step)
                self.writer.add_histogram(f"probes/{index}/generated", data.generated_probe_scores[:, index], step)
            fixed_parent, real, noise_a, noise_b = self.preview
            first, _ = self.generator.forward_prepared(fixed_parent, noise_a)
            second, _ = self.generator.forward_prepared(fixed_parent, noise_b)
            self.writer.add_scalar("diversity/fixed_parent_rms", (first - second).square().mean().sqrt().item(), step)
            for name, value in (("parent", expand_parent(fixed_parent.patch)), ("real", real),
                                ("generated_a", first), ("generated_b", second)):
                self.writer.add_image(f"images/{name}", make_logging_image_grid(value, self.config.preview_count), step)
            for name, image in comparison_images(
                fixed_parent.patch, real, first, second,
                normalization=self.normalization, parent_std=fixed_parent.std,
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
            step=step, critic=self.critic.state_dict(), generator=self.generator.state_dict(),
            generator_optimizer=self.gopt.state_dict(), critic_optimizer=self.copt.state_dict(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.config.device) if torch.device(self.config.device).type == "cuda" else None,
        ), temporary)
        temporary.replace(path)
        save_scalar_parameters(self.generator, self.config.scalar_cache_path)
