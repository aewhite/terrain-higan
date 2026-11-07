"""Frozen references use independent noise and detached, source-specific means."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from terrain_higan.dataset_stats import TERRAIN_STATS
from terrain_higan.etopo.sampling import PatchMeanSampler
from terrain_higan.projects.patch_generator_etopo.export import save_generator_checkpoint
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.training.generated_patches import GenerateReferencePatchesStage, load_reference_generator
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes
from terrain_higan.training.training_loop import TrainingContext


@pytest.mark.parametrize("source", ["input", "pdf"])
def test_frozen_reference_conditioning_augmentation_and_gradients(source):
    size, count = 4, 8
    generator = PatchGenerator(z_level=1, patch_size=size, patch_deviation_divisor=0.1)
    before = {name: value.clone() for name, value in generator.state_dict().items()}
    crops = torch.linspace(-0.5, 0.5, count).reshape(count, 1, 1, 1).expand(count, 1, 3, 3).requires_grad_()
    data = SimpleNamespace(input_metric_patches=crops, input_map=torch.full((count, 1, 13, 13), 99.))
    pdf = torch.tensor([[-0.5, 0., 0.5], [0., 1., 0.]])
    sampler = PatchMeanSampler(pdf) if source == "pdf" else None
    stage = GenerateReferencePatchesStage(generator, patches_per_batch=count, mean_sampler=sampler)
    calls = []
    handle = generator.register_forward_hook(
        lambda module, args, output: calls.append((args[0].clone(), args[1].clone(), output[0].clone())),
    )
    with patch("torch.randint", return_value=torch.arange(8).reshape(count, 1, 1, 1)):
        stage.run(TrainingContext(1, data))
    handle.remove()
    noise, targets, raw = calls[0]
    if source == "input":
        torch.testing.assert_close(targets, crops.mean((2, 3)))
    else:
        # The zero-density outer bins are never sampled; offsets stay in the
        # central bin rather than using the selected input-patch means.
        assert (targets.abs() <= 0.25).all()
        assert not torch.equal(targets, crops.mean((2, 3)))
    assert noise.shape == (count, *generator.noise_shape)
    assert not torch.equal(noise[0], noise[1])
    assert targets.grad_fn is None and not targets.requires_grad
    assert data.real_patches.shape == (count, 1, size, size)
    assert not data.real_patches.requires_grad and not data.real_patches.is_inference()
    torch.testing.assert_close(data.real_patches.flatten(2).sort().values, raw.flatten(2).sort().values)
    assert not torch.equal(data.real_patches, raw)
    assert not generator.training and all(not parameter.requires_grad for parameter in generator.parameters())
    for name, value in generator.state_dict().items():
        torch.testing.assert_close(value, before[name])
    # Ordinary no-grad references must still permit downstream critic backward.
    critic = torch.nn.Conv2d(1, 1, size)
    critic(data.real_patches).mean().backward()
    assert critic.weight.grad is not None
    assert crops.grad is None and all(parameter.grad is None for parameter in generator.parameters())


@pytest.mark.parametrize("mismatch", [None, "level", "shape", "divisor", "normalization"])
def test_reference_checkpoint_calibration_is_validated(tmp_path, mismatch):
    divisor = TERRAIN_STATS[1].patch_deviation_divisor
    generator = PatchGenerator(z_level=1, patch_size=4, patch_deviation_divisor=divisor)
    if mismatch == "normalization":
        generator.normalization = replace(generator.normalization, std_m=generator.normalization.std_m * 2)
    checkpoint = tmp_path / "generator.pt"
    save_generator_checkpoint(generator, checkpoint, z_level=1)
    probes = PatchHyperplanes(count=4, z_level=1, patch_size=4)
    if mismatch == "divisor":
        probes.patch_deviation_divisor.mul_(2)
    kwargs = dict(z_level=2 if mismatch == "level" else 1, patch_size=6 if mismatch == "shape" else 4,
                  probes=probes, device=torch.device("cpu"))
    if mismatch:
        with pytest.raises(ValueError):
            load_reference_generator(checkpoint, **kwargs)
    else:
        loaded = load_reference_generator(checkpoint, **kwargs)
        assert not loaded.training and all(not parameter.requires_grad for parameter in loaded.parameters())


def test_input_reference_count_must_match_fake_count():
    generator = PatchGenerator(z_level=1, patch_size=4, patch_deviation_divisor=0.1)
    stage = GenerateReferencePatchesStage(generator, patches_per_batch=2)
    with pytest.raises(ValueError, match="count"):
        stage.run(TrainingContext(1, SimpleNamespace(input_metric_patches=torch.zeros(3, 1, 3, 3))))
