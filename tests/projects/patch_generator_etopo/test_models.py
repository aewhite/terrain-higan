"""Check patch shapes, target means, normalization, and fixed probe behavior.

These tests cover the generator's numerical contract across z0-z20 without
requiring terrain shards or a CUDA device.
"""

from pathlib import Path

import pytest
import torch
from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.etopo.normalization import (
    level_elevation_clip_range,
)
from terrain_higan.etopo.dct_scaling import DCTPatchTransform
from terrain_higan.dataset_stats import load_dct_log_magnitude_shift
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator, save_generator_checkpoint
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes, sorted_hyperplane_loss
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator, normalize_patch
from terrain_higan.projects.patch_generator_etopo.stages import patch_drift_loss


@pytest.mark.parametrize("z_level", (*range(11), 11, 20))
def test_generator_shapes_mean_and_canonical_normalization(z_level):
    torch.manual_seed(20 + z_level)
    size = PATCH_SIZES[z_level]
    generator = make_generator(z_level=z_level, patch_size=size)
    feature_shapes = []
    handle = generator.encoder.register_forward_hook(lambda module, args, output: feature_shapes.append(output.shape))
    noise = torch.randn(3, *generator.noise_shape, requires_grad=True)
    targets = torch.tensor([[-0.5], [0.], [0.5]], requires_grad=True)
    patch, normalized, drift, raw, scale, mean, log_std = generator(noise, targets)
    handle.remove()
    assert feature_shapes == [(3, generator.context_channels, 1, 1)]
    assert patch.shape == normalized.shape == raw.shape == (3, 1, size, size)
    assert drift.shape == scale.shape == (3, 1, 1, 1) and drift.requires_grad
    torch.testing.assert_close(patch.mean((2, 3)), targets, rtol=1e-5, atol=3e-7)
    std, expected_mean = torch.std_mean(patch, dim=(2, 3), correction=0, keepdim=True)
    expected = torch.asinh(2 * (patch - expected_mean) / std)
    torch.testing.assert_close(normalized, expected)
    torch.testing.assert_close(mean, targets, atol=3e-7, rtol=1e-5)
    torch.testing.assert_close(log_std, std.flatten(1).log())
    (patch.square().mean() + normalized.square().mean()).backward()
    assert torch.isfinite(noise.grad).all() and noise.grad.abs().sum() > 0
    assert torch.isfinite(targets.grad).all() and targets.grad.abs().sum() > 0
    assert not torch.equal(generator(torch.zeros(1, *generator.noise_shape), targets[:1].detach())[0],
                           generator(torch.ones(1, *generator.noise_shape), targets[:1].detach())[0])


def test_checkpoint_round_trip_preserves_normalization_and_scale(tmp_path):
    model = make_generator(z_level=0, patch_size=3,
                           encoder_layer_specs="c8/k3 c4/k3 c2/k3",
                           generator_layer_specs="c8/k3 c4/k3 c1/k1").eval()
    with torch.no_grad():
        model.output_log_scale.bias.fill_(-3.)
        model.output_response.hs.fill_(-0.4)
        model.output_response.vs.fill_(0.3)
    path = tmp_path / "generator.pt"
    save_generator_checkpoint(model, path, z_level=0)
    loaded = load_patch_generator(path)
    noise, targets = torch.randn(4, *model.noise_shape), torch.randn(4, 1)
    assert loaded.architecture == model.architecture
    assert not loaded.training
    with torch.inference_mode():
        torch.testing.assert_close(loaded(noise, targets), model(noise, targets))
        torch.testing.assert_close(loaded.train()(noise, targets), model.train()(noise, targets))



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


def test_config_independent_level_artifact_paths_and_invalid_counts():
    config = PatchGeneratorConfig(z_level=10, run_name="example", model_dir=Path("models"))
    assert config.dataset_z_level == 10 and config.patch_size == 10
    assert config.model_run_dir == Path("models/z10/example")
    synthetic = PatchGeneratorConfig(z_level=20, run_name="example", model_dir=Path("models"))
    assert synthetic.patch_size == 10
    assert synthetic.model_run_dir == Path("models/z20/example")
    assert synthetic.predecessor_checkpoint == Path("models/z19/latest/generator.pt")
    with pytest.raises(ValueError, match="must not exceed"):
        PatchGeneratorConfig(patches_per_batch=10, candidates_per_batch=2)
    with pytest.raises(ValueError, match="0..20"):
        PatchGeneratorConfig(z_level=21)


def test_generator_config_and_model_layouts_agree_for_all_levels():
    for z in range(21):
        config = PatchGeneratorConfig(z_level=z)
        model = make_generator(z_level=config.z_level, patch_size=config.patch_size)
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
        make_generator(z_level=0, patch_size=3, **specs)


def test_coordinates_and_context_reach_both_generator_branches():
    torch.manual_seed(83)
    model = make_generator(z_level=0, patch_size=3,
                           encoder_layer_specs="c8/k3 c4/k3 c2/k3",
                           generator_layer_specs="c8/k3 c4/k3 c1/k1")
    # Exercise feature/context fusion with nontrivial learned weights.
    torch.nn.init.normal_(model.generator_first_layer.linear.weight, std=0.1)
    noise = torch.randn(2, *model.noise_shape, requires_grad=True)
    elevations = torch.tensor([[-0.5], [0.5]], requires_grad=True)
    inputs, encoded, contexts = [], [], []
    handles = [
        model.encoder_first_layer.register_forward_pre_hook(lambda module, args: inputs.append(args)),
        model.encoder.register_forward_hook(lambda module, args, output: encoded.append(output)),
        model.generator_first_layer.register_forward_pre_hook(lambda module, args: contexts.append(args)),
    ]
    _, normalized, drift, _, _, _, _ = model(noise, elevations)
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


def test_unsupported_checkpoint_format_is_rejected(tmp_path):
    path = tmp_path / "generator.pt"
    torch.save({"format_version": -1}, path)
    with pytest.raises(ValueError, match="Unsupported patch generator checkpoint format"):
        load_patch_generator(path)


def test_drift_loss_penalizes_the_offset_hidden_by_mean_correction():
    model = make_generator(z_level=0, patch_size=3)
    with torch.no_grad():
        model.convolutions[-1].weight.zero_()
        model.convolutions[-1].bias.fill_(1)
    target = torch.tensor([[-1.], [1.]])
    patch, normalized, drift, _, _, _, _ = model(torch.randn(2, *model.noise_shape), target)
    torch.testing.assert_close(patch, target.reshape(2, 1, 1, 1).expand_as(patch))
    torch.testing.assert_close(drift, (model.output_response(torch.tensor(1.))).expand_as(drift))
    loss = patch_drift_loss(drift)
    assert loss > 0 and torch.isfinite(normalized).all()
    loss.backward()
    assert model.convolutions[-1].bias.grad.item() > 0
    # Opposite patch offsets must not cancel in the loss.
    opposite = torch.tensor([-2., 2.]).reshape(2, 1, 1, 1)
    torch.testing.assert_close(patch_drift_loss(opposite), torch.tensor(4.))


def test_unrestricted_outputs_and_learned_response():
    model = make_generator(z_level=0, patch_size=3)
    target = torch.tensor([[100.], [-100.]])
    patch, normalized, drift, _, _, _, _ = model(torch.randn(2, *model.noise_shape), target)
    torch.testing.assert_close(patch.mean((2, 3)), target)
    torch.testing.assert_close(normalized, normalize_patch(patch)[0])
    patch.square().mean().backward()
    assert not hasattr(model, "patch_deviation_scalar")
    assert not any("patch_deviation_scalar" in key for key in model.state_dict())
    for parameter in model.output_response.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad)
        assert parameter.grad.abs() > 0
    assert not any("clipper" in key for key in model.state_dict())


def test_per_patch_scale_changes_relief_before_critic_normalization():
    torch.manual_seed(29)
    model = make_generator(z_level=10, patch_size=10).double()
    noise = torch.randn(2, *model.noise_shape, dtype=torch.float64)
    targets = torch.tensor([[-1.], [1.]], dtype=torch.float64)
    elevation = targets.reshape(-1, 1, 1, 1)
    with torch.no_grad():
        unscaled, unscaled_asinh, unscaled_drift, _, initial_scale, _, unscaled_log_std = model(noise, targets)
        model.output_log_scale.weight[0, -1] = 2
        model.output_log_scale.bias.fill_(-2)
    patch, normalized, drift, _, scale, _, log_std = model(noise, targets)
    torch.testing.assert_close(initial_scale, torch.ones_like(initial_scale))
    torch.testing.assert_close(scale, targets.new_tensor([-4., 0.]).exp().reshape(2, 1, 1, 1))
    torch.testing.assert_close(patch - elevation, scale * (unscaled - elevation), atol=2e-7, rtol=1e-5)
    torch.testing.assert_close(patch.mean((2, 3)), targets)
    torch.testing.assert_close(drift, scale * unscaled_drift)
    torch.testing.assert_close(normalized, unscaled_asinh)
    torch.testing.assert_close(log_std, unscaled_log_std + scale.flatten(1).log())
    log_std.square().mean().backward()
    assert model.output_log_scale.weight.grad.abs().sum() > 0
    torch.testing.assert_close(model.eval()(noise, targets), patch)


def make_generator(**kwargs):
    config = PatchGeneratorConfig(z_level=kwargs["z_level"])
    return PatchGenerator(**{
        "encoder_layer_specs": config.encoder_layer_specs,
        "generator_layer_specs": config.generator_layer_specs,
        **kwargs,
    })
