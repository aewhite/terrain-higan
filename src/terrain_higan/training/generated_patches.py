"""Frozen patch-generator references for field and upscaler training."""

from pathlib import Path

import torch

from terrain_higan.etopo.sampling import PatchMeanSampler
from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes
from terrain_higan.training.real_patches import random_rotate_and_flip
from terrain_higan.training.training_loop import TrainingContext


def load_reference_generator(
    path: Path, *, z_level: int, patch_size: int,
    probes: PatchHyperplanes, device: torch.device,
) -> PatchGenerator:
    generator = load_patch_generator(path, device=device, expected_z_level=z_level)
    if generator.patch_size != patch_size:
        raise ValueError("Reference generator patch size differs from the training patches")
    if generator.normalization != probes.normalization:
        raise ValueError("Reference generator elevation normalization differs from z0")
    if not torch.allclose(generator.patch_deviation_divisor, probes.patch_deviation_divisor):
        raise ValueError("Reference generator and hyperplanes use different patch-deviation divisors")
    return generator.requires_grad_(False)


class GenerateReferencePatchesStage:
    def __init__(
        self, generator: PatchGenerator, *, patches_per_batch: int,
        mean_sampler: PatchMeanSampler | None = None,
    ) -> None:
        self.generator = generator.eval().requires_grad_(False)
        self._count = patches_per_batch
        self._mean_sampler = mean_sampler

    @torch.no_grad()
    def run(self, context: TrainingContext) -> None:
        data = context.step_data
        # Upscaler targets come from the selected predecessor metric crops,
        # excluding the convolution halo and any learned upscaler bias.
        targets = (self._mean_sampler.sample(self._count) if self._mean_sampler is not None
                   else data.input_metric_patches.mean(dim=(2, 3)).detach())
        if targets.shape != (self._count, 1):
            raise ValueError("Reference target count must match the generated patch count")
        targets = targets.to(self.generator.patch_deviation_divisor)
        noise = torch.randn(self._count, *self.generator.noise_shape, device=targets.device, dtype=targets.dtype)
        patches, _, _ = self.generator(noise, targets)
        # Use ordinary no-grad tensors: critic weight gradients save these
        # inputs during backward, which inference-mode tensors cannot support.
        data.real_patches = random_rotate_and_flip(patches)
