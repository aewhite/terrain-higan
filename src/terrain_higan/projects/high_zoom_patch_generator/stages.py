"""Coarse/detail adversarial training with a detached, frozen refiner branch."""
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from terrain_higan.projects.high_zoom_patch_generator.export import save_generator
from terrain_higan.projects.high_zoom_patch_generator.models import NOISE_SIZE, centered_patch_inputs, denormalize_deviation, expand_parent
from terrain_higan.projects.high_zoom_patch_generator.losses import conditional_mean_loss, standardize_projections
from terrain_higan.projects.high_zoom_patch_generator.visualization import comparison_image, normalized_patch_image
from terrain_higan.projects.stochastic_patch_refiner.models import frozen_refinement
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss
from terrain_higan.training.patch_losses import critic_loss_components, generator_adversarial_loss
from terrain_higan.training.real_patches import extract_crops, random_crops
from terrain_higan.visualization.grids import make_logging_image_grid


@dataclass
class StepData:
    real_coarse: torch.Tensor = field(init=False)
    mean_context: torch.Tensor = field(init=False)
    fields: torch.Tensor = field(init=False)
    mean_errors: torch.Tensor = field(init=False)
    paired_mean_errors: torch.Tensor = field(init=False)
    patches: torch.Tensor = field(init=False)
    parents: torch.Tensor = field(init=False)
    teacher: torch.Tensor = field(init=False)
    crop_rows: torch.Tensor = field(init=False)
    crop_columns: torch.Tensor = field(init=False)
    probe_scores: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)


class TrainStage:
    def __init__(self, generator, coarse_critic, detail_critic, refiner, coarse_probes, fine_probes,
                 generator_optimizer, coarse_optimizer, detail_optimizer, config, *, mean_divisor):
        self.generator, self.coarse, self.detail = generator, coarse_critic, detail_critic
        self.refiner, self.coarse_probes, self.fine_probes, self.config = refiner, coarse_probes, fine_probes, config
        self.mean_divisor = mean_divisor
        self.gopt, self.copt, self.dopt = generator_optimizer, coarse_optimizer, detail_optimizer
        self.gparams = tuple(generator.parameters())
        self.cparams, self.dparams = tuple(coarse_critic.parameters()), tuple(detail_critic.parameters())

    def run(self, context):
        data = context.step_data
        count, device = len(data.real_coarse), data.real_coarse.device
        # Two independent draws at each exact mean context estimate mean bias
        # without treating the finite maps' sampling variance as an error.
        all_fields, raw = self.generator.forward_with_raw(
            torch.randn(2 * count, 1, NOISE_SIZE, NOISE_SIZE, device=device),
            torch.cat((data.mean_context, data.mean_context)))
        fields, _ = all_fields.chunk(2)
        raw_std = raw.std((2, 3), correction=0)
        raw_std_loss = (raw_std - 1).square().mean()
        sinh_scale = self.generator.sinh_scale.detach().clone()
        output_scale = self.generator.output_scale.detach().clone()
        scales = dict(sinh_scale=sinh_scale, output_scale=output_scale)
        patches, rows, columns = random_crops(fields, 10)
        parents = F.avg_pool2d(patches, 2)
        teacher = frozen_refinement(self.refiner, parents)
        coarse_real, coarse_fake = self.coarse(torch.cat((data.real_coarse, parents)), **scales).chunk(2)
        # Conditioning stays fixed; detail_inputs differentiates the candidate's
        # residual through its own pooled baseline, excluding block-mean gradients.
        parent_context = parents.detach()
        detail_real, detail_fake = self.detail(torch.cat((teacher, patches)),
                                               torch.cat((parent_context, parent_context)), **scales).chunk(2)
        coarse_adv, coarse_center, coarse_l1 = critic_loss_components(coarse_real, coarse_fake)
        detail_adv, detail_center, detail_l1 = critic_loss_components(detail_real, detail_fake)
        coarse_loss = (coarse_adv + self.config.critic_center_loss_weight * coarse_center
                       + self.config.critic_l1_loss_weight * coarse_l1)
        detail_loss = (detail_adv + self.config.critic_center_loss_weight * detail_center
                       + self.config.critic_l1_loss_weight * detail_l1)
        real_normalized = centered_patch_inputs(data.real_coarse, **scales)[0]
        fake_normalized = centered_patch_inputs(parents, **scales)[0]
        self.coarse_probes.refresh()
        generated_coarse_probes, real_coarse_probes = standardize_projections(
            self.coarse_probes(fake_normalized), self.coarse_probes(real_normalized))
        coarse_hyperplane = sorted_hyperplane_loss(generated_coarse_probes, real_coarse_probes)
        # Compare the full centered 10x10 patches, with a detached teacher
        # reference. Fine probes are independent of the 5x5 structural probes.
        teacher_normalized = centered_patch_inputs(teacher, **scales)[0]
        generated_normalized = centered_patch_inputs(patches, **scales)[0]
        self.fine_probes.refresh()
        generated_fine_probes, teacher_fine_probes = standardize_projections(
            self.fine_probes(generated_normalized), self.fine_probes(teacher_normalized))
        fine_hyperplane = sorted_hyperplane_loss(generated_fine_probes, teacher_fine_probes)
        g_coarse, g_detail = generator_adversarial_loss(coarse_fake), generator_adversarial_loss(detail_fake)
        # Keep the exact post-sinh mean target, but correct raw-network bias
        # instead of allowing this loss to shrink either amplitude scale.
        deviation_mean, paired_deviation_mean = denormalize_deviation(raw, **scales).mean((2, 3)).chunk(2)
        mean_loss = conditional_mean_loss(deviation_mean, paired_deviation_mean, divisor=self.mean_divisor)
        total = (self.config.coarse_loss_weight * g_coarse + self.config.detail_loss_weight * g_detail
                 + self.config.hyperplane_loss_weight * coarse_hyperplane
                 + self.config.fine_hyperplane_loss_weight * fine_hyperplane + self.config.mean_loss_weight * mean_loss
                 + self.config.raw_std_loss_weight * raw_std_loss)
        for optimizer in (self.gopt, self.copt, self.dopt):
            optimizer.zero_grad(set_to_none=True)
        ggrads = torch.autograd.grad(total, self.gparams, retain_graph=True)
        critic_grads = torch.autograd.grad(coarse_loss + detail_loss, self.cparams + self.dparams)
        assign_gradients(self.gparams, ggrads)
        assign_gradients(self.cparams, critic_grads[:len(self.cparams)])
        assign_gradients(self.dparams, critic_grads[len(self.cparams):])
        for optimizer in (self.gopt, self.copt, self.dopt):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        data.fields, data.patches, data.parents, data.teacher = fields.detach(), patches.detach(), parents.detach(), teacher
        data.mean_errors, data.paired_mean_errors = deviation_mean.detach(), paired_deviation_mean.detach()
        data.crop_rows, data.crop_columns = rows, columns
        data.probe_scores = {
            "coarse": {"real": real_coarse_probes.detach(), "generated": generated_coarse_probes.detach()},
            "fine": {"teacher": teacher_fine_probes.detach(), "generated": generated_fine_probes.detach()},
        }
        data.scores = {name: value.detach() for name, value in (
            ("coarse_real", coarse_real), ("coarse_generated", coarse_fake),
            ("detail_reference", detail_real), ("detail_generated", detail_fake))}
        data.metrics = {name: value.detach() for name, value in (
            ("loss/generator", total), ("loss/coarse_generator", g_coarse), ("loss/detail_generator", g_detail),
            ("loss/coarse_hyperplane", coarse_hyperplane), ("loss/fine_hyperplane", fine_hyperplane),
            ("loss/mean_control", mean_loss),
            ("loss/raw_std", raw_std_loss), ("generator/raw_std", raw_std.mean()),
            ("generator/deviation_mean", (deviation_mean + paired_deviation_mean).mean() / 2),
            ("generator/map_mean_rms", torch.cat((deviation_mean, paired_deviation_mean)).square().mean().sqrt()),
            ("generator/sinh_scale", sinh_scale), ("generator/sinh_multiplier", sinh_scale.exp()),
            ("generator/output_scale", output_scale), ("generator/output_multiplier", output_scale.exp()),
            ("loss/coarse_critic", coarse_loss), ("loss/detail_critic", detail_loss),
            ("loss/coarse_critic_adversarial", coarse_adv), ("loss/detail_critic_adversarial", detail_adv),
            ("loss/coarse_critic_center", coarse_center), ("loss/detail_critic_center", detail_center),
            ("loss/coarse_critic_l1", coarse_l1), ("loss/detail_critic_l1", detail_l1),
            ("preservation/teacher_parent_max_error", (F.avg_pool2d(teacher, 2) - parents).abs().max()),
            ("sampling/generated_flat_fraction", (parents.std((1, 2, 3), correction=0) == 0).float().mean()),
        )}


class LogStage:
    def __init__(self, config, generator, refiner, writer, normalization):
        self.config, self.generator, self.refiner, self.writer = config, generator, refiner, writer
        self.normalization = normalization
        self.preview = None

    @torch.no_grad()
    def run(self, context):
        data, step = context.step_data, context.step_number
        if self.preview is None:
            count = min(self.config.preview_count, len(data.mean_context))
            rng = torch.Generator(device=data.mean_context.device).manual_seed(self.config.seed + 2)
            noise = torch.randn(count, 1, 34, 34, generator=rng, device=data.mean_context.device)
            teacher_noise = torch.randn(count, *self.refiner.noise_shape, generator=rng, device=data.mean_context.device)
            self.preview = (data.mean_context[:count].clone(), data.real_coarse[:count].clone(), noise, teacher_noise,
                            data.crop_rows[:count].clone(), data.crop_columns[:count].clone())
        if step % self.config.log_every_steps == 0:
            for name, value in data.metrics.items():
                self.writer.add_scalar(name, value.item(), step)
            for name, value in data.scores.items():
                self.writer.add_histogram(f"scores/{name}", value, step)
            for name, value in (("reference_means", data.mean_context),
                                ("generated_means", data.parents.mean((2, 3))),
                                ("reference_stds", data.real_coarse.std((2, 3), correction=0)),
                                ("generated_stds", data.parents.std((2, 3), correction=0))):
                self.writer.add_histogram(f"coarse/{name}", value, step)
        if step % self.config.image_every_steps == 0:
            for stage, populations in data.probe_scores.items():
                for population, scores in populations.items():
                    for index in range(scores.shape[1]):
                        self.writer.add_histogram(f"probes/{stage}/{index}/{population}", scores[:, index], step)
            means, real, noise, teacher_noise, rows, columns = self.preview
            fields = self.generator(noise, means)
            patches = extract_crops(fields, rows, columns, 10)
            parents = F.avg_pool2d(patches, 2)
            teacher = frozen_refinement(self.refiner, parents, noise=teacher_noise)
            self.writer.add_image("images/generated_terrain", make_logging_image_grid(fields, self.config.preview_count), step)
            self.writer.add_image("images/generated_patches_normalized",
                                  normalized_patch_image(patches, normalization=self.normalization), step)
            self.writer.add_image("images/coarse_structure_comparison", comparison_image(
                real, parents, normalization=self.normalization,
                titles=("Predecessor terrain", "Generated terrain, pooled")), step)
            teacher_detail = teacher - expand_parent(parents)
            generated_detail = patches - expand_parent(parents)
            self.writer.add_image("images/fine_detail_comparison", comparison_image(
                teacher_detail, generated_detail, signed=True,
                normalization=self.normalization,
                titles=("Frozen refiner detail", "Main generator detail")), step)
            self.writer.flush()


class CheckpointStage:
    def __init__(self, config, generator, coarse, detail, optimizers, normalization, calibration, provenance):
        self.config, self.generator, self.coarse, self.detail = config, generator, coarse, detail
        self.optimizers = optimizers
        self.normalization, self.calibration, self.provenance = normalization, calibration, provenance

    def run(self, context):
        step = context.step_number
        if step % self.config.checkpoint_every_steps and step != self.config.num_steps:
            return
        save_generator(self.generator, self.config.model_run_dir / "generator.pt", z_level=self.config.z_level,
                       normalization=self.normalization, calibration=self.calibration, provenance=self.provenance)
        path = self.config.model_run_dir / "training_state.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(dict(step=step, generator=self.generator.state_dict(), coarse_critic=self.coarse.state_dict(),
                        detail_critic=self.detail.state_dict(),
                        optimizers={name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.config.device),
                        provenance=self.provenance), temporary)
        temporary.replace(path)
