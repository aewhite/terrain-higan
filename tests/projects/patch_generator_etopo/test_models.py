"""Check patch shapes, target means, normalization, and fixed probe behavior.

These tests cover the generator's numerical contract across z0-z20 without
requiring terrain shards or a CUDA device.
"""

from pathlib import Path

import pytest
import torch

from terrain_higan.etopo.analyze_patches import evaluate_patch_hyperplanes, fit_patch_hyperplanes
from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.etopo.normalization import (
    SYNTHETIC_STD_SCALES,
    scale_patch_deviations,
    level_elevation_clip_range,
)
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator, save_generator_checkpoint
from terrain_higan.projects.patch_generator_etopo.hyperplanes import PatchHyperplanes, sorted_hyperplane_loss
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import patch_drift_loss, real_targets


@pytest.mark.parametrize("z_level", range(21))
def test_generator_shapes_mean_and_canonical_normalization(z_level):
    torch.manual_seed(20 + z_level)
    size = PATCH_SIZES[z_level]
    generator = PatchGenerator(z_level=z_level, patch_size=size, patch_deviation_divisor=0.1)
    feature_shapes = []
    handle = generator.encoder.register_forward_hook(lambda module, args, output: feature_shapes.append(output.shape))
    noise = torch.randn(3, *generator.noise_shape, requires_grad=True)
    targets = torch.tensor([[-0.5], [0.], [0.5]], requires_grad=True)
    patch, normalized, drift = generator(noise, targets)
    handle.remove()
    assert feature_shapes == [(3, generator.context_channels, 1, 1)]
    assert patch.shape == normalized.shape == (3, 1, size, size)
    assert drift.shape == (3, 1, 1, 1) and drift.requires_grad
    torch.testing.assert_close(patch.mean((2, 3)), targets, rtol=1e-5, atol=3e-7)
    expected = torch.asinh((patch - patch.mean((2, 3), keepdim=True)) / 0.1)
    torch.testing.assert_close(normalized, expected)
    (patch.square().mean() + normalized.square().mean()).backward()
    assert torch.isfinite(noise.grad).all() and noise.grad.abs().sum() > 0
    assert torch.isfinite(targets.grad).all() and targets.grad.abs().sum() > 0
    assert not torch.equal(generator(torch.zeros(1, *generator.noise_shape), targets[:1].detach())[0],
                           generator(torch.ones(1, *generator.noise_shape), targets[:1].detach())[0])


def test_checkpoint_round_trip_preserves_normalization(tmp_path):
    model = PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=0.123,
                           encoder_layer_specs="c8/k3 c4/k3 c2/k3",
                           generator_layer_specs="c8/k3 c4/k3 c1/k1").eval()
    path = tmp_path / "generator.pt"
    save_generator_checkpoint(model, path, z_level=0)
    loaded = load_patch_generator(path)
    noise, targets = torch.randn(4, *model.noise_shape), torch.randn(4, 1)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(noise, targets), model(noise, targets))
    assert loaded.architecture == model.architecture
    assert not loaded.training
    # Preserve existing spatial-noise checkpoints saved before the branch rename.
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["architecture"]["decoder_layer_specs"] = checkpoint["architecture"].pop("generator_layer_specs")
    checkpoint["state_dict"] = {
        name.replace("generator_first_layer.", "decoder_first_layer.", 1): value
        for name, value in checkpoint["state_dict"].items()
    }
    torch.save(checkpoint, path)
    renamed = load_patch_generator(path)
    with torch.inference_mode():
        torch.testing.assert_close(renamed(noise, targets), model(noise, targets))


@pytest.mark.parametrize("z_level", (0, 1, 11, 20))
def test_fixed_probes_agree_with_analysis_export_and_are_frozen(z_level):
    size = PATCH_SIZES[z_level]
    patches = torch.randn(16, 1, size, size) * 0.2 + torch.linspace(-2, 2, 16).reshape(-1, 1, 1, 1)
    artifact = fit_patch_hyperplanes(patches, z_level, count=4, batch_size=7)
    probes = PatchHyperplanes(artifact, z_level=z_level, patch_size=size)
    assert not list(probes.parameters())
    expected = evaluate_patch_hyperplanes(patches, artifact)
    torch.testing.assert_close(probes(probes.normalize(patches)), expected)
    # Test translation itself at high precision; adding 4 in float32 quantizes
    # the input and small high-zoom divisors amplify that separate rounding error.
    precise = patches.double()
    torch.testing.assert_close(probes.normalize(precise + 4), probes.normalize(precise), atol=1e-10, rtol=1e-10)
    with pytest.raises(ValueError, match="level/patch shape"):
        PatchHyperplanes(artifact, z_level=(z_level + 1) % 21, patch_size=size)


def test_probe_loss_matches_distributions_by_rank_and_detaches_reals():
    real = torch.randn(12, 4, requires_grad=True)
    assert sorted_hyperplane_loss(real.flip(0), real).item() == 0
    generated = (real.detach() + 0.5).requires_grad_()
    loss = sorted_hyperplane_loss(generated, real)
    torch.testing.assert_close(loss, torch.tensor(0.25))
    torch.testing.assert_close(sorted_hyperplane_loss(generated.flip(0), real.roll(3, 0)), loss)
    loss.backward()
    assert real.grad is None
    assert torch.isfinite(generated.grad).all() and generated.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="shapes"):
        sorted_hyperplane_loss(generated[:2], real)


def test_probe_loss_sorts_1024_measurements_per_probe_without_mixing_16_probes():
    measurements = torch.arange(1024, dtype=torch.float64).reshape(1024, 1)
    probe_offsets = 4096 * torch.arange(16, dtype=torch.float64).reshape(1, 16)
    real = measurements + probe_offsets
    # Shuffle the batch independently in every probe. All 16 distributions match.
    generated = torch.stack([real[:, probe].roll(probe + 1) for probe in range(16)], dim=1)
    assert real.shape == generated.shape == (1024, 16)
    assert sorted_hyperplane_loss(generated, real).item() == 0

    # Swapping probe identities preserves the pooled values, but every probe's
    # distribution is now wrong. Neither flattening nor sorting rows may hide it.
    swapped_probes = real.flip(1)
    expected = (probe_offsets.flip(1) - probe_offsets).square().mean()
    assert expected > 0
    torch.testing.assert_close(sorted_hyperplane_loss(swapped_probes, real), expected, rtol=0, atol=0)


@pytest.mark.parametrize("z_level", (0, 10, 11, 20))
def test_target_sources_and_mean_preservation(z_level):
    patches = torch.randn(4, 1, PATCH_SIZES[z_level], PATCH_SIZES[z_level])
    actual = real_targets(patches, z_level)
    if z_level <= 10:
        assert actual is patches
    else:
        torch.testing.assert_close(actual, scale_patch_deviations(patches, SYNTHETIC_STD_SCALES[z_level - 11]))
    torch.testing.assert_close(actual.mean((2, 3)), patches.mean((2, 3)), atol=1e-7, rtol=1e-5)


def test_config_independent_level_artifact_paths_and_invalid_counts():
    config = PatchGeneratorConfig(z_level=20, run_name="example", model_dir=Path("models"))
    assert config.dataset_z_level == 10 and config.patch_size == 10
    assert config.model_run_dir == Path("models/z20/example")
    assert config.hyperplanes_path.name == "z20_patch_hyperplanes.pt"
    with pytest.raises(ValueError, match="must not exceed"):
        PatchGeneratorConfig(patches_per_batch=10, candidates_per_batch=2)
    with pytest.raises(ValueError, match="0..20"):
        PatchGeneratorConfig(z_level=21)


def test_generator_config_and_model_layouts_agree_for_all_levels():
    for z in range(21):
        config = PatchGeneratorConfig(z_level=z)
        model = PatchGenerator(z_level=config.z_level, patch_size=config.patch_size, patch_deviation_divisor=0.1)
        assert model.noise_shape == (1, config.patch_size + 4, config.patch_size + 4)
        assert model.architecture["encoder_layer_specs"] == config.encoder_layer_specs
        assert model.architecture["generator_layer_specs"] == config.generator_layer_specs


@pytest.mark.parametrize("specs", (
    {"encoder_layer_specs": "c8/k3"},
    {"encoder_layer_specs": "c8/k3 c4/k3 c2/k3 c1/k3"},
    {"generator_layer_specs": "c8/k3 c4/k3"},
    {"generator_layer_specs": "c8/k3/s2 c4/k3 c1/k1"},
    {"generator_layer_specs": "c8/k3 c4/k2 c1/k1"},
    {"generator_layer_specs": "c32/k3 c4/k3 c1/k1"},
))
def test_generator_rejects_layouts_that_break_its_shape_contract(specs):
    with pytest.raises(ValueError, match="Generator"):
        PatchGeneratorConfig(z_level=0, **specs)
    with pytest.raises(ValueError, match="Generator"):
        PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=0.1, **specs)


def test_coordinates_and_context_reach_both_generator_branches():
    torch.manual_seed(83)
    model = PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=0.1,
                           encoder_layer_specs="c8/k3 c4/k3 c2/k3",
                           generator_layer_specs="c8/k3 c4/k3 c1/k1")
    # The default zero modulation initially blocks gradients into the encoder.
    # Exercise the learned-context path once that modulation has become nonzero.
    torch.nn.init.normal_(model.generator_first_layer.linear.weight, std=0.1)
    noise = torch.randn(2, *model.noise_shape, requires_grad=True)
    elevations = torch.tensor([[-0.5], [0.5]], requires_grad=True)
    inputs, encoded, contexts = [], [], []
    handles = [
        model.encoder_first_layer.register_forward_pre_hook(lambda module, args: inputs.append(args)),
        model.encoder.register_forward_hook(lambda module, args, output: encoded.append(output)),
        model.generator_first_layer.register_forward_pre_hook(lambda module, args: contexts.append(args)),
    ]
    _, normalized, drift = model(noise, elevations)
    for handle in handles:
        handle.remove()
    encoder_inputs, encoder_context = inputs[0]
    generator_inputs, generator_context = contexts[0]
    assert encoder_inputs is generator_inputs
    torch.testing.assert_close(encoder_inputs[:, :1], noise)
    torch.testing.assert_close(encoder_context, elevations)
    axis = torch.linspace(-2, 2, 7)
    torch.testing.assert_close(encoder_inputs[:, 1], axis.reshape(1, 1, 7).expand(2, 7, 7))
    torch.testing.assert_close(encoder_inputs[:, 2], axis.reshape(1, 7, 1).expand(2, 7, 7))
    torch.testing.assert_close(generator_context[:, :-1], encoded[0].flatten(1))
    torch.testing.assert_close(generator_context[:, -1:], elevations)
    (normalized.square().mean() + drift.square().mean()).backward()
    assert torch.isfinite(noise.grad).all() and noise.grad.abs().sum() > 0
    for branch in (model.encoder_first_layer, model.encoder, model.generator_first_layer, model.convolutions):
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in branch.parameters())
        assert any(parameter.grad.abs().sum() > 0 for parameter in branch.parameters())


def test_old_dense_generator_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "old_generator.pt"
    torch.save({"format_version": 1}, path)
    with pytest.raises(ValueError, match="older dense generators are incompatible"):
        load_patch_generator(path)


def test_drift_loss_penalizes_the_offset_hidden_by_mean_correction():
    model = PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=0.1)
    with torch.no_grad():
        model.convolutions[-1].weight.zero_()
        model.convolutions[-1].bias.fill_(1)
    target = torch.tensor([[-1.], [1.]])
    patch, normalized, drift = model(torch.randn(2, *model.noise_shape), target)
    torch.testing.assert_close(patch, target.reshape(2, 1, 1, 1).expand_as(patch))
    torch.testing.assert_close(drift, (torch.sinh(torch.tensor(1.)) * 0.1).expand_as(drift))
    loss = patch_drift_loss(drift, model.patch_deviation_divisor)
    assert loss > 0 and torch.isfinite(normalized).all()
    loss.backward()
    assert model.convolutions[-1].bias.grad.item() > 0
    # Opposite patch offsets must not cancel in the loss.
    opposite = torch.tensor([-2., 2.]).reshape(2, 1, 1, 1)
    torch.testing.assert_close(patch_drift_loss(opposite, torch.tensor(2.)), torch.tensor(1.))


def test_level_clip_follows_mean_correction_and_normalization_uses_clipped_patch():
    class FixedPrediction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            values = torch.tensor([-5., -1., 0., -1., 0., 1., 0., 1., 5.]).reshape(1, 1, 3, 3)
            self.prediction = torch.nn.Parameter(values)

        def forward(self, features):
            return self.prediction.expand(features.shape[0], -1, -1, -1)

    model = PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=0.1)
    model.convolutions = FixedPrediction()
    target = torch.zeros(1, 1)
    patch, normalized, drift = model(torch.zeros(1, *model.noise_shape), target)
    lower, upper = level_elevation_clip_range(0)
    assert patch.min() == lower and patch.max() == upper
    assert not torch.allclose(patch.mean((2, 3)), target)
    torch.testing.assert_close(normalized, torch.asinh(
        (patch - patch.mean((2, 3), keepdim=True)) / model.patch_deviation_divisor,
    ))
    assert drift.requires_grad


@pytest.mark.parametrize("z_level", range(21))
@pytest.mark.parametrize("direction", (1., -1.))
def test_level_clip_keeps_recovery_gradients_for_out_of_range_targets(z_level, direction):
    size = PATCH_SIZES[z_level]
    model = PatchGenerator(z_level=z_level, patch_size=size, patch_deviation_divisor=0.1)
    with torch.no_grad():
        model.convolutions[-1].weight.zero_()
        model.convolutions[-1].bias.zero_()
    lower, upper = level_elevation_clip_range(z_level)
    stats = TERRAIN_STATS[z_level]
    assert (lower, upper) == (stats.dataset_minimum_value, stats.dataset_maximum_value)
    targets = torch.tensor([[lower - 1.], [upper + 1.]], requires_grad=True)
    patch, normalized, _ = model(torch.zeros(2, *model.noise_shape), targets)
    torch.testing.assert_close(patch[0], torch.full((1, size, size), lower))
    torch.testing.assert_close(patch[1], torch.full((1, size, size), upper))
    torch.testing.assert_close(normalized, torch.zeros_like(normalized), atol=1e-5, rtol=0)
    (direction * (patch[1].sum() - patch[0].sum())).backward()
    expected_gradient = [-float(size**2), float(size**2)] if direction > 0 else [0., 0.]
    torch.testing.assert_close(targets.grad.flatten(), torch.tensor(expected_gradient))


@pytest.mark.parametrize("z_level", (1, 2, 10, 11, 20))
def test_checkpoint_zoom_restores_level_bounds_without_changing_state_layout(tmp_path, z_level):
    size = PATCH_SIZES[z_level]
    model = PatchGenerator(z_level=z_level, patch_size=size, patch_deviation_divisor=0.1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    path = tmp_path / "generator.pt"
    save_generator_checkpoint(model, path, z_level=z_level)
    # Version-2 checkpoints already store zoom outside the architecture and did
    # not store clipper parameters, including when they used the global clip.
    checkpoint = torch.load(path, weights_only=True)
    assert "z_level" not in checkpoint["architecture"]
    loaded = load_patch_generator(path, expected_z_level=z_level)
    assert loaded.z_level == z_level
    assert loaded.state_dict().keys() == model.state_dict().keys()
    lower, upper = level_elevation_clip_range(z_level)
    with torch.inference_mode():
        patch, _, _ = loaded(torch.zeros(2, *loaded.noise_shape), torch.tensor([[lower - 1.], [upper + 1.]]))
    torch.testing.assert_close(patch[0], torch.full((1, size, size), lower), rtol=0, atol=0)
    torch.testing.assert_close(patch[1], torch.full((1, size, size), upper), rtol=0, atol=0)
    with pytest.raises(ValueError, match="zoom level"):
        save_generator_checkpoint(model, tmp_path / "wrong.pt", z_level=0)
