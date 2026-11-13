"""Equal-level sampling, adversarial optimization, and TensorBoard diagnostics."""
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from terrain_higan.etopo.sampling import select_pdf_weighted_patches
from terrain_higan.training.real_patches import random_rotate_and_flip
from terrain_higan.training.gradients import assign_gradients
from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss
from terrain_higan.projects.scale_invariant_upscaler.losses import shuffle_critic_pairs, paired_adversarial_losses
from terrain_higan.projects.scale_invariant_upscaler.models import (
    upscale_input_map_2x, model_space_residuals, normalize_patches,
    patch_moments, normalize_residual_inputs,
)
from terrain_higan.projects.scale_invariant_upscaler.export import save_generator_checkpoint


@dataclass
class StepData:
    candidate_z7: torch.Tensor = field(init=False)
    candidate_z8: torch.Tensor = field(init=False)
    candidate_z9: torch.Tensor = field(init=False)
    candidate_z10: torch.Tensor = field(init=False)
    real_patches: torch.Tensor = field(init=False)
    inputs: torch.Tensor = field(init=False)
    z_levels: torch.Tensor = field(init=False)
    generated_patches: torch.Tensor = field(init=False)
    model_residuals: torch.Tensor = field(init=False)
    residual_block_means: torch.Tensor = field(init=False)
    real_residuals: torch.Tensor = field(init=False)
    real_loss_inputs: torch.Tensor = field(init=False)
    generated_loss_inputs: torch.Tensor = field(init=False)
    real_probe_scores: torch.Tensor = field(init=False)
    generated_probe_scores: torch.Tensor = field(init=False)
    pair_scores: torch.Tensor = field(init=False)
    pair_labels: torch.Tensor = field(init=False)
    loss_histograms: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    critic_loss: torch.Tensor = field(init=False)
    generator_adversarial_loss: torch.Tensor = field(init=False)
    hyperplane_loss: torch.Tensor = field(init=False)


class SelectPatchesStage:
    def __init__(self, config, pdfs):
        self.config, self.pdfs = config, pdfs

    @torch.no_grad()
    def run(self, context):
        data = context.step_data
        selected = []
        for z in self.config.z_levels:
            candidates = getattr(data, f"candidate_z{z}")
            # Retain nonflat targets even when their pooled parents are flat:
            # fixed zoom normalization no longer divides by parent std.
            candidates = random_rotate_and_flip(candidates)
            nonflat = candidates.amax(dim=(1, 2, 3)) != candidates.amin(dim=(1, 2, 3))
            candidates = candidates[nonflat]
            sample_count = self.config.patches_per_batch // len(self.config.z_levels)
            if len(candidates) < sample_count:
                raise ValueError(
                    f"z{z} has only {len(candidates)} nonflat candidate patches; need {sample_count}. "
                    "Increase candidates_per_level or reduce patches_per_batch."
                )
            indices = select_pdf_weighted_patches(
                candidates, self.pdfs[z], sample_count=sample_count,
                central_fraction=self.config.inverse_pdf_weight_central_fraction,
                cap_stddevs=self.config.inverse_pdf_weight_cap_stddevs,
            )
            selected.append(candidates[indices])
        data.real_patches = torch.cat(selected)
        # Augmentation preserves row order, so labels follow the selected level groups.
        data.z_levels = torch.tensor(self.config.z_levels, device=data.real_patches.device).repeat_interleave(sample_count)
        data.inputs = F.avg_pool2d(data.real_patches, 2)


class TrainStage:
    def __init__(self, generator, critic, probes, generator_optimizer, critic_optimizer, config):
        self.generator, self.critic, self.probes = generator, critic, probes
        self.generator_parameters = tuple(generator.parameters())
        self.critic_parameters = tuple(critic.parameters())
        self.generator_optimizer, self.critic_optimizer = generator_optimizer, critic_optimizer
        self.config = config

    def run(self, context):
        data = context.step_data
        noise = torch.randn(len(data.inputs), *self.generator.noise_shape, device=data.inputs.device)
        generated, residuals, block_means = self.generator.forward_for_training(data.inputs, noise, data.z_levels)
        with torch.no_grad():
            scales = self.generator.patch_scales(data.z_levels)
            normalized_base, input_mean = normalize_patches(data.inputs.detach(), scales)
            base = upscale_input_map_2x(normalized_base)
            real_residuals = model_space_residuals(data.real_patches.detach(), data.inputs.detach(),
                                                   self.generator.residual_divisors(data.z_levels),
                                                   patch_scale=scales)
        real_loss_inputs = normalize_residual_inputs(real_residuals)
        generated_loss_inputs = normalize_residual_inputs(residuals)
        # Identical compression for both slots; generator gradients remain live.
        pair_inputs, pair_labels = shuffle_critic_pairs(real_loss_inputs, generated_loss_inputs)
        self.critic_optimizer.zero_grad(set_to_none=True)
        pair_scores = self.critic(pair_inputs, base, input_mean)
        adversarial, generator_adversarial = paired_adversarial_losses(pair_scores, pair_labels)
        centering, l1 = pair_scores.mean(0).square().mean(), pair_scores.abs().mean()
        critic_loss = (adversarial + self.config.critic_center_loss_weight * centering
                       + self.config.critic_l1_loss_weight * l1)
        self.generator_optimizer.zero_grad(set_to_none=True)
        self.probes.refresh()
        generated_probes = self.probes(generated_loss_inputs)
        real_probes = self.probes(real_loss_inputs)
        hyperplane = sorted_hyperplane_loss(generated_probes, real_probes)
        # Penalize the decoder before hard correction, in unscaled model units.
        parent = block_means.square().mean()
        total = (generator_adversarial + self.config.hyperplane_loss_weight * hyperplane
                 + self.config.parent_mean_loss_weight * parent)
        generator_gradients = torch.autograd.grad(total, self.generator_parameters, retain_graph=True)
        critic_gradients = torch.autograd.grad(critic_loss, self.critic_parameters)
        assign_gradients(self.generator_parameters, generator_gradients)
        assign_gradients(self.critic_parameters, critic_gradients)
        self.generator_optimizer.step()
        self.critic_optimizer.step()
        self.generator_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        data.generated_patches = generated.detach()
        data.model_residuals = residuals.detach()
        data.residual_block_means = block_means.detach()
        data.real_residuals = real_residuals
        data.real_loss_inputs = real_loss_inputs.detach()
        data.generated_loss_inputs = generated_loss_inputs.detach()
        data.real_probe_scores = real_probes.detach()
        data.generated_probe_scores = generated_probes.detach()
        data.pair_scores, data.pair_labels = pair_scores.detach(), pair_labels.detach()
        data.critic_loss = critic_loss.detach()
        data.generator_adversarial_loss = generator_adversarial.detach()
        data.hyperplane_loss = hyperplane.detach()
        mean, std = patch_moments(data.generated_patches)
        real_mean, real_std = patch_moments(data.real_patches.detach())
        data.metrics = {name: value.detach() for name, value in (
            ("loss/critic", critic_loss), ("loss/critic_adversarial", adversarial),
            ("loss/critic_center", centering), ("loss/critic_l1", l1),
            ("loss/generator", total), ("loss/generator_adversarial", generator_adversarial),
            ("loss/generator_hyperplane", hyperplane), ("loss/generator_parent_mean", parent),
            ("loss/generator_parent_mean_weighted", parent * self.config.parent_mean_loss_weight),
            ("elevations/generated_means", mean.mean()), ("elevations/generated_stds", std.mean()),
            ("elevations/real_means", real_mean.mean()), ("elevations/real_stds", real_std.mean()),
        )}
        with torch.no_grad():
            critic_scores = data.pair_scores
            margin = (2 * data.pair_labels - 1) * critic_scores
            parent_errors = data.residual_block_means.square().mean((1, 2, 3))
            # These distributions reduce to the corresponding scalar loss. Probe
            # errors are matched by rank, not by the original patch ordering.
            data.loss_histograms = {
                "loss/critic_adversarial": F.elu(-margin).mean(1),
                "loss/critic_center": critic_scores.mean(0).square(),
                "loss/critic_l1": critic_scores.abs().mean(1),
                "loss/generator_adversarial": F.elu(margin).mean(1),
                "loss/generator_hyperplane": (data.generated_probe_scores.sort(dim=0).values
                                    - data.real_probe_scores.sort(dim=0).values).square().mean(1),
                "loss/generator_parent_mean": parent_errors,
                "loss/generator_parent_mean_weighted": parent_errors * self.config.parent_mean_loss_weight,
            }


class LogStage:
    def __init__(self, config, generator, writer, normalization):
        self.config, self.generator, self.writer = config, generator, writer
        self.normalization = normalization
        self.preview_inputs = self.preview_targets = self.preview_noise = None
        self.preview_z_levels = None

    @torch.no_grad()
    def run(self, context):
        from terrain_higan.visualization.grids import make_logging_image_grid
        from terrain_higan.projects.scale_invariant_upscaler.visualization import grayscale_grid

        step, data = context.step_number, context.step_data
        config, writer = self.config, self.writer
        if self.preview_inputs is None:
            # Spread fixed previews over the selected contiguous level groups.
            count = min(config.preview_count, len(data.inputs))
            indices = torch.linspace(0, len(data.inputs) - 1, count, device=data.inputs.device).long()
            self.preview_inputs = data.inputs[indices].clone()
            self.preview_targets = data.real_patches[indices].clone()
            self.preview_z_levels = data.z_levels[indices].clone()
            rng = torch.Generator(device=data.inputs.device).manual_seed(config.seed + 1)
            self.preview_noise = torch.randn(count, *self.generator.noise_shape, generator=rng, device=data.inputs.device)
        if step % config.log_every_steps == 0:
            for tag, value in data.metrics.items():
                writer.add_scalar(tag, value.item(), step)
            for tag, values in data.loss_histograms.items():
                writer.add_histogram(tag, values, step)
            writer.add_histogram("scores/critic_pair", data.pair_scores, step)
            writer.add_histogram("scores/critic_pair_margin", (2 * data.pair_labels - 1) * data.pair_scores, step)
            writer.add_scalar("scores/critic_pair_accuracy",
                              ((data.pair_scores >= 0) == data.pair_labels.bool()).float().mean().item(), step)
            residual_mean, residual_std = patch_moments(data.model_residuals)
            writer.add_histogram("residuals/model", data.model_residuals, step)
            writer.add_histogram("residuals/real_model", data.real_residuals, step)
            writer.add_histogram("residuals/real_asinh", normalize_residual_inputs(data.real_residuals), step)
            writer.add_histogram("residuals/model_asinh", normalize_residual_inputs(data.model_residuals), step)
            writer.add_histogram("residuals/block_means_before", data.residual_block_means, step)
            writer.add_histogram("residuals/block_means_after", F.avg_pool2d(data.model_residuals, 2), step)
            writer.add_histogram("residuals/real_block_means", F.avg_pool2d(data.real_residuals, 2), step)
            writer.add_histogram("residuals/means", residual_mean, step)
            writer.add_histogram("residuals/stds", residual_std, step)
            writer.add_histogram("residuals/sums", data.model_residuals.sum((2, 3)), step)
            mean, std = patch_moments(data.generated_patches)
            real_mean, real_std = patch_moments(data.real_patches)
            writer.add_histogram("elevations/real", data.real_patches, step)
            writer.add_histogram("elevations/generated", data.generated_patches, step)
            writer.add_histogram("elevations/real_means", real_mean, step)
            writer.add_histogram("elevations/generated_means", mean, step)
            writer.add_histogram("elevations/real_stds", real_std, step)
            writer.add_histogram("elevations/generated_stds", std, step)
            writer.add_histogram("preservation/parent_errors", F.avg_pool2d(data.generated_patches, 2) - data.inputs, step)
            for index in range(data.real_probe_scores.shape[1]):
                writer.add_histogram(f"probes/{index}/real", data.real_probe_scores[:, index], step)
                writer.add_histogram(f"probes/{index}/generated", data.generated_probe_scores[:, index], step)
            for z in config.z_levels:
                patches = data.real_patches[data.z_levels == z]
                writer.add_scalar(f"sampling/z{z}_count", len(patches), step)
                writer.add_histogram(f"sampling/z{z}_means", patches.mean((1, 2, 3)), step)
        if step % config.image_every_steps == 0:
            generated = self.generator(self.preview_inputs, self.preview_noise, self.preview_z_levels)
            baseline = upscale_input_map_2x(self.preview_inputs)
            for tag, patches in (("input", self.preview_inputs), ("baseline", baseline),
                                 ("real_patches", self.preview_targets), ("generated_patches", generated)):
                writer.add_image(f"images/{tag}", make_logging_image_grid(patches, max_images=config.preview_count), step)
            for tag, patches in (("real", self.preview_targets), ("generated", generated)):
                writer.add_image(f"normalized/{tag}", grayscale_grid(normalize_patches(
                    patches, self.generator.patch_scales(self.preview_z_levels),
                )[0]), step)
            writer.add_image("residual/generated", grayscale_grid(generated - baseline), step)
            # Repeated application to a fixed center crop reveals accumulated drift.
            current = self.preview_inputs
            for level in range(3):
                current_output = self.generator(current, self.preview_noise, self.preview_z_levels)
                writer.add_image(f"recursive/step_{level + 1}",
                                 make_logging_image_grid(current_output, max_images=config.preview_count), step)
                current = current_output[..., 2:7, 2:7]
            writer.flush()
        if step % config.checkpoint_every_steps == 0:
            save_generator_checkpoint(self.generator, config.model_run_dir / "generator.pt",
                                      normalization=self.normalization, training_z_levels=config.z_levels)
