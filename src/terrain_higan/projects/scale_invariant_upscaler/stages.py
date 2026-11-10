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
    normalize_patches, parent_mean_errors, parent_mean_loss, patch_moments,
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
    generated_patches: torch.Tensor = field(init=False)
    normalized_residuals: torch.Tensor = field(init=False)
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
            # Test pixel range rather than rounded std: any constant patch is
            # flat, while arbitrarily small but nonzero terrain variation stays.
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
        data.real_patches = random_rotate_and_flip(torch.cat(selected))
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
        generated, residuals = self.generator.forward_with_residuals(data.inputs, noise)
        normalized, mean, std = normalize_patches(generated)
        real_normalized, real_mean, real_std = normalize_patches(data.real_patches.detach())
        # Generated pixels and moment context retain gradients in either slot.
        pair_inputs, pair_means, pair_stds, pair_labels = shuffle_critic_pairs(
            real_normalized, normalized, real_mean, mean, real_std, std,
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        pair_scores = self.critic(pair_inputs, pair_means, pair_stds)
        adversarial, generator_adversarial = paired_adversarial_losses(pair_scores, pair_labels)
        centering, l1 = pair_scores.mean(0).square().mean(), pair_scores.abs().mean()
        critic_loss = (adversarial + self.config.critic_center_loss_weight * centering
                       + self.config.critic_l1_loss_weight * l1)
        self.generator_optimizer.zero_grad(set_to_none=True)
        self.probes.refresh()
        generated_probes = self.probes(normalized)
        real_probes = self.probes(real_normalized)
        hyperplane = sorted_hyperplane_loss(generated_probes, real_probes)
        parent = parent_mean_loss(generated, data.inputs)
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
        data.normalized_residuals = residuals.detach()
        data.real_probe_scores = real_probes.detach()
        data.generated_probe_scores = generated_probes.detach()
        data.pair_scores, data.pair_labels = pair_scores.detach(), pair_labels.detach()
        data.critic_loss = critic_loss.detach()
        data.generator_adversarial_loss = generator_adversarial.detach()
        data.hyperplane_loss = hyperplane.detach()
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
            parent_errors = parent_mean_errors(data.generated_patches, data.inputs).square().mean((1, 2, 3))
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
            residual_mean, residual_std = patch_moments(data.normalized_residuals)
            writer.add_histogram("residuals/normalized", data.normalized_residuals, step)
            writer.add_histogram("residuals/means", residual_mean, step)
            writer.add_histogram("residuals/stds", residual_std, step)
            writer.add_histogram("residuals/sums", data.normalized_residuals.sum((2, 3)), step)
            _, mean, std = normalize_patches(data.generated_patches)
            _, real_mean, real_std = normalize_patches(data.real_patches)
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
            for z, patches in zip(config.z_levels, data.real_patches.chunk(len(config.z_levels))):
                writer.add_scalar(f"sampling/z{z}_count", len(patches), step)
                writer.add_histogram(f"sampling/z{z}_means", patches.mean((1, 2, 3)), step)
        if step % config.image_every_steps == 0:
            generated = self.generator(self.preview_inputs, self.preview_noise)
            baseline = F.interpolate(self.preview_inputs, scale_factor=2, mode="nearest")
            for tag, patches in (("input", self.preview_inputs), ("baseline", baseline),
                                 ("real_patches", self.preview_targets), ("generated_patches", generated)):
                writer.add_image(f"images/{tag}", make_logging_image_grid(patches, max_images=config.preview_count), step)
            for tag, patches in (("real", self.preview_targets), ("generated", generated)):
                writer.add_image(f"normalized/{tag}", grayscale_grid(normalize_patches(patches)[0]), step)
            writer.add_image("residual/generated", grayscale_grid(generated - baseline), step)
            # Repeated application to a fixed center crop reveals accumulated drift.
            current = self.preview_inputs
            for level in range(3):
                current_output = self.generator(current, self.preview_noise)
                writer.add_image(f"recursive/step_{level + 1}",
                                 make_logging_image_grid(current_output, max_images=config.preview_count), step)
                current = current_output[..., 2:7, 2:7]
            writer.flush()
        if step % config.checkpoint_every_steps == 0:
            save_generator_checkpoint(self.generator, config.model_run_dir / "generator.pt",
                                      normalization=self.normalization, training_z_levels=config.z_levels)
