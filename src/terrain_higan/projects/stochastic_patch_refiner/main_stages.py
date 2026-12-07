"""Train and log one main refiner with independently routed critics."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from terrain_higan.projects.stochastic_patch_refiner.main_data import si_residual
from terrain_higan.projects.stochastic_patch_refiner.models import ParentInputs, expand_parent, frozen_refinement
from terrain_higan.projects.stochastic_patch_refiner.stages import critic_interpolation_loss
from terrain_higan.projects.stochastic_patch_refiner.visualization import main_comparison_images
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.visualization.grids import make_logging_image_grid


@dataclass
class MainStepData:
    parent: ParentInputs = field(init=False)
    fabdem_weight: torch.Tensor = field(init=False)
    below: torch.Tensor = field(init=False)
    above: torch.Tensor = field(init=False)
    generated: torch.Tensor = field(init=False)
    metrics: dict = field(default_factory=dict)


def weighted_projection_loss(generated, reference, weights, batch_size):
    """Integrate the squared difference of weighted empirical quantiles."""
    generated, order = generated.T.sort(dim=1)
    reference, reference_order = reference.detach().T.sort(dim=1)
    with torch.no_grad():
        weights = weights.detach().double()
        generated_cdf = weights[order].cumsum(dim=1)
        reference_cdf = weights[reference_order].cumsum(dim=1)
        generated_cdf[:, -1] = reference_cdf[:, -1] = weights.sum()
        ends = torch.cat((generated_cdf, reference_cdf), dim=1).sort(dim=1).values
        widths = torch.diff(ends, dim=1, prepend=ends.new_zeros((len(ends), 1)))
        left = torch.searchsorted(generated_cdf, ends).clamp_max(generated.shape[1] - 1)
        right = torch.searchsorted(reference_cdf, ends).clamp_max(reference.shape[1] - 1)
    differences = generated.gather(1, left) - reference.gather(1, right)
    return (differences.square() * widths.to(differences)).sum(dim=1).mean() / batch_size


class MainTrainStage:
    def __init__(self, config, generator, critics, teachers, probes, generator_optimizer, critic_optimizers):
        self.config, self.generator, self.probes = config, generator, probes
        self.critics, self.teachers = critics, teachers
        self.gopt, self.copts = generator_optimizer, critic_optimizers
        self.gparams = tuple(generator.parameters())
        self.cparams = {name: tuple(critic.parameters()) for name, critic in critics.items()}

    def _branch(self, name, parent, generated_si, weights, batch_size):
        critic = self.critics[name]
        normalize = self.generator.normalize_si_residual
        reference = frozen_refinement(self.teachers[name], parent.patch)
        real_si = si_residual(reference, parent.patch, parent.std).to(generated_si)
        residuals = normalize(torch.cat((real_si, generated_si)))
        conditioning = tuple(value.to(residuals) for value in (parent.normalized, parent.mean, parent.log_std))
        real, fake = critic(residuals, *(torch.cat((value, value)) for value in conditioning)).chunk(2)
        weights = weights.to(real)

        def reduce(values):
            return (values.mean(dim=1) * weights).sum() / batch_size

        critic_adversarial = reduce(F.elu(fake) + F.elu(-real))
        center = (((real + fake) * weights[:, None]).sum(dim=0) / (2 * weights.sum())).square().mean()
        center = center * weights.sum() / batch_size
        l1 = reduce((real.abs() + fake.abs()) / 2)
        interpolation = real.new_zeros(())
        if self.config.critic_interpolation_loss_weight:
            interpolation = critic_interpolation_loss(
                critic, normalize, real_si, generated_si, real, fake, conditioning,
                weights=weights, batch_size=batch_size,
            )
        critic_loss = (critic_adversarial + self.config.critic_center_loss_weight * center
                       + self.config.critic_l1_loss_weight * l1
                       + self.config.critic_interpolation_loss_weight * interpolation)
        adversarial = reduce(F.elu(-fake))
        hyperplane = real.new_zeros(())
        if self.probes is not None:
            real_probes, fake_probes = self.probes(residuals).chunk(2)
            hyperplane = weighted_projection_loss(fake_probes, real_probes, weights, batch_size)
        metrics = dict(critic=critic_loss, critic_adversarial=critic_adversarial, critic_center=center,
                       critic_l1=l1, critic_interpolation=interpolation,
                       generator_adversarial=adversarial, generator_hyperplane=hyperplane)
        return metrics

    def run(self, context):
        data = context.step_data
        parent = data.parent
        batch_size = len(parent.patch)
        noise = torch.randn(batch_size, *self.generator.noise_shape, device=parent.patch.device)
        generated, generated_si, block_means = self.generator.forward_prepared(parent, noise, return_linear_residual=True)
        parent_mean = block_means.square().mean()
        zero = generated.new_zeros(())
        adversarial = hyperplane = critic_loss = zero
        active = []
        metrics = {}
        if self.probes is not None:
            self.probes.refresh()

        for name, weights in (("predecessor", 1 - data.fabdem_weight), ("fabdem", data.fabdem_weight)):
            metrics[f"routing/{name}_mean_weight"] = weights.mean()
            indices = (weights > 0).nonzero(as_tuple=True)[0]
            if indices.numel():
                selected = ParentInputs(*(value[indices] for value in parent))
                branch = self._branch(name, selected, generated_si[indices], weights[indices], batch_size)
                adversarial = adversarial + branch["generator_adversarial"]
                hyperplane = hyperplane + branch["generator_hyperplane"]
                critic_loss = critic_loss + branch["critic"]
                active.append(name)
            else:
                branch = dict.fromkeys(("critic", "critic_adversarial", "critic_center", "critic_l1",
                                        "critic_interpolation", "generator_adversarial", "generator_hyperplane"), zero)
            metrics.update({f"loss/{name}/{key}": value.detach() for key, value in branch.items()})

        generator_loss = (adversarial + self.config.hyperplane_loss_weight * hyperplane
                          + self.config.parent_mean_loss_weight * parent_mean)
        critic_params = tuple(parameter for name in active for parameter in self.cparams[name])
        self.gopt.zero_grad(set_to_none=True)
        for name in active:
            self.copts[name].zero_grad(set_to_none=True)
        ggrads = torch.autograd.grad(generator_loss, self.gparams, retain_graph=True)
        cgrads = torch.autograd.grad(critic_loss, critic_params)
        assign_gradients(self.gparams, ggrads)
        assign_gradients(critic_params, cgrads)
        self.gopt.step()
        self.gopt.zero_grad(set_to_none=True)
        for name in active:
            self.copts[name].step()
            self.copts[name].zero_grad(set_to_none=True)

        data.generated = generated.detach()
        data.metrics = metrics | {name: value.detach() for name, value in (
            ("loss/generator", generator_loss), ("loss/critic", critic_loss),
            ("loss/generator_adversarial", adversarial), ("loss/generator_hyperplane", hyperplane),
            ("loss/generator_parent_mean", parent_mean), ("routing/below_fraction", data.below.float().mean()),
            ("routing/above_fraction", data.above.float().mean()),
            ("routing/transition_fraction", (~(data.below | data.above)).float().mean()),
            ("preservation/parent_max_error", (F.avg_pool2d(data.generated, 2) - parent.patch).abs().max()),
        )}


@dataclass(frozen=True)
class MainPreview:
    parent: ParentInputs
    weight: torch.Tensor
    references: dict[str, torch.Tensor]
    noises: tuple[torch.Tensor, torch.Tensor]


class MainLogStage:
    def __init__(self, config, generator, teachers, writer, normalization):
        self.config, self.writer = config, writer
        self.generator, self.teachers, self.normalization = generator, teachers, normalization
        self.preview = None

    def _build_preview(self, data):
        parent = data.parent
        count = min(self.config.preview_count, len(parent.patch))
        per_band, remainder = divmod(count, 3)
        bands = (data.below, ~(data.below | data.above), data.above)
        indices = torch.cat([band.nonzero(as_tuple=True)[0][:per_band + (index < remainder)]
                             for index, band in enumerate(bands)])
        available = torch.ones_like(data.below)
        available[indices] = False
        indices = torch.cat((indices, available.nonzero(as_tuple=True)[0][:count - len(indices)]))
        indices = indices[parent.mean.flatten()[indices].argsort()]
        fixed = ParentInputs(*(value[indices] for value in parent))
        weights = data.fabdem_weight[indices]
        rng = torch.Generator(device=parent.patch.device).manual_seed(self.config.seed + 1)

        def noise(count, model):
            return torch.randn(count, *model.noise_shape, device=parent.patch.device, generator=rng)

        base = expand_parent(fixed.patch)
        references = {}
        for name, active in (("predecessor", weights < 1), ("fabdem", weights > 0)):
            reference = base.clone()
            parents = fixed.patch[active]
            if len(parents):
                teacher = self.teachers[name]
                reference[active] = frozen_refinement(teacher, parents, noise=noise(len(parents), teacher))
            references[name] = reference
        return MainPreview(fixed, weights, references, (noise(count, self.generator), noise(count, self.generator)))

    def _write_preview(self, step):
        preview = self.preview
        parent = preview.parent
        first, second = (self.generator.forward_prepared(parent, noise)[0] for noise in preview.noises)
        self.writer.add_scalar("diversity/fixed_parent_rms", (first - second).square().mean().sqrt().item(), step)
        for name, value in (("parent", expand_parent(parent.patch)), ("generated_a", first), ("generated_b", second)):
            self.writer.add_image(f"images/{name}", make_logging_image_grid(value, self.config.preview_count), step)
        for name, active in (("predecessor", preview.weight < 1), ("fabdem", preview.weight > 0)):
            teacher = preview.references[name][active]
            if len(teacher):
                self.writer.add_image(f"images/{name}_teacher", make_logging_image_grid(teacher, self.config.preview_count), step)
                self.writer.add_image(f"images/{name}_student", make_logging_image_grid(first[active], self.config.preview_count), step)
        for name, image in main_comparison_images(
            parent.patch, preview.references["predecessor"], preview.references["fabdem"], first, second,
            normalization=self.normalization, fabdem_weight=preview.weight,
        ).items():
            self.writer.add_image(f"images/{name}", image, step)
        self.writer.flush()

    @torch.no_grad()
    def run(self, context):
        data, step = context.step_data, context.step_number
        if step in (1, self.config.num_steps) or step % self.config.log_every_steps == 0:
            for name, value in data.metrics.items():
                self.writer.add_scalar(name, value.item(), step)
            self.writer.add_histogram("routing/fabdem_weights", data.fabdem_weight, step)
        if step in (1, self.config.num_steps) or step % self.config.image_every_steps == 0:
            if self.preview is None:
                self.preview = self._build_preview(data)
            self._write_preview(step)
