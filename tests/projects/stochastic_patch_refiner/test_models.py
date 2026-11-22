import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models.patch_normalization import normalize_patch, patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.models import (
    PatchRefiner, PatchCritic, center_blocks, expand_parent, patch_std, prepare_parent,
)


def test_parent_conservation_noise_and_mean_conditioning():
    torch.manual_seed(3)
    model = PatchRefiner()
    parent = torch.randn(3, 1, 5, 5)
    mean = parent.mean((2, 3))
    noise = torch.randn(3, *model.noise_shape, requires_grad=True)
    output = model(parent, mean, noise)
    assert output.shape == (3, 1, 10, 10)
    torch.testing.assert_close(F.avg_pool2d(output, 2), parent, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(model(parent, mean, noise), output)
    alternative = model(parent, mean, torch.randn_like(noise))
    assert (alternative - output).square().mean() > 1e-12
    assert not torch.equal(model(parent, mean + 0.5, noise), output)
    noise_gradient, = torch.autograd.grad(output.square().sum(), noise)
    assert torch.isfinite(noise_gradient).all()
    assert noise_gradient.abs().sum() > 0


def test_generator_encodes_whole_patch_context_and_spatial_coordinates():
    model = PatchRefiner()
    parent = torch.arange(25.).reshape(1, 1, 5, 5) / 10
    mean = parent.mean((2, 3))
    noise = torch.arange(225.).reshape(1, 9, 5, 5) / 225
    seen = []
    encoded_inputs, encoded_outputs, projection_inputs = [], [], []

    def record_encoder(module, args, output):
        encoded_inputs.append(args[0])
        encoded_outputs.append(output)

    handles = [
        model.first.register_forward_pre_hook(lambda module, args: seen.append(args)),
        model.context_encoder.register_forward_hook(record_encoder),
        model.context_projection.register_forward_pre_hook(lambda module, args: projection_inputs.append(args[0])),
    ]
    output = model(parent, mean, noise)
    for handle in handles:
        handle.remove()
    inputs, context = seen[0]
    assert inputs.shape == (1, 4, 15, 15)
    torch.testing.assert_close(F.pixel_unshuffle(inputs[:, 1:2], 3), noise)
    std = patch_std(parent)
    normalized = torch.asinh(2 * (parent - mean[..., None, None]) / std)
    torch.testing.assert_close(inputs[:, :1], F.interpolate(normalized, scale_factor=3, mode='nearest'))
    torch.testing.assert_close(encoded_inputs[0][:, :1], normalized)
    torch.testing.assert_close(encoded_inputs[0][:, 1:], noise)
    assert encoded_outputs[0].shape == (1, 32, 1, 1)
    assert projection_inputs[0].shape == (1, 34, 1, 1)
    torch.testing.assert_close(projection_inputs[0][:, :32], encoded_outputs[0])
    torch.testing.assert_close(projection_inputs[0][:, 32:, 0, 0], torch.cat((mean, std.log().flatten(1)), dim=1))
    assert context.shape == (1, 16)
    torch.testing.assert_close(context, model.context_projection(projection_inputs[0]).flatten(1))
    axis = torch.linspace(-1, 1, 15)
    torch.testing.assert_close(inputs[0, 2], axis[None].expand(15, -1))
    torch.testing.assert_close(inputs[0, 3], axis[:, None].expand(-1, 15))
    assert output.shape[-2:] == (10, 10)
    assert all(layer.padding == (0, 0) for layer in model.modules() if isinstance(layer, nn.Conv2d))


def test_distant_noise_affects_output_through_global_context():
    torch.manual_seed(17)
    model = PatchRefiner()
    parent = torch.randn(2, 1, 5, 5)
    noise = torch.randn(2, *model.noise_shape, requires_grad=True)
    output = model(parent, parent.mean((2, 3)), noise)
    output[..., 0, 0].sum().backward()
    # Bottom-right noise maps to the far end of the 15x15 field and is outside
    # the top-left output's local convolution/block-correction receptive field.
    assert torch.isfinite(noise.grad).all()
    assert noise.grad[..., 4, 4].abs().sum() > 0
    for branch in (model.context_encoder, model.context_projection):
        assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in branch.parameters())
        assert sum(parameter.grad.abs().sum() for parameter in branch.parameters()) > 0


def test_standardization_is_shared_and_log_std_tracks_scale():
    parent = torch.arange(25.).reshape(1, 1, 5, 5) / 10
    transformed = parent * 3 + 7
    prepared = prepare_parent(parent, *patch_std_mean(parent))
    transformed_prepared = prepare_parent(transformed, *patch_std_mean(transformed))
    torch.testing.assert_close(prepared.normalized, transformed_prepared.normalized)
    torch.testing.assert_close(transformed_prepared.log_std, prepared.log_std + torch.tensor(3.).log())
    candidate = expand_parent(parent) + torch.randn(1, 1, 10, 10) * 2
    actual, mean, log_std = normalize_patch(candidate)
    candidate_std = patch_std(candidate)
    expected = torch.asinh(2 * (candidate - candidate.mean((2, 3), keepdim=True)) / candidate_std)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(mean, candidate.mean((2, 3)))
    torch.testing.assert_close(log_std, candidate_std.log().flatten(1))


def test_learned_response_precedes_block_projection_and_unstandardization():
    class FixedPrediction(nn.Module):
        def forward(self, features):
            raw = torch.tensor([[0., 0.7], [1.2, -0.3]], device=features.device)
            return raw.repeat(5, 5)[None, None].expand(len(features), -1, -1, -1)

    model = PatchRefiner()
    model.network = FixedPrediction()
    with torch.no_grad():
        model.output_log_scale.bias.fill_(torch.tensor(2.).log())
    parent = torch.arange(25.).reshape(1, 1, 5, 5) / 10
    raw = model.network(parent)
    output = model(parent, parent.mean((2, 3)), torch.randn(1, *model.noise_shape))
    response = raw.sinh()
    expected = expand_parent(parent) + center_blocks(2 * response) * patch_std(parent)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(F.avg_pool2d(output, 2), parent)
    assert not torch.allclose(output, expand_parent(parent) + center_blocks(raw) * patch_std(parent))


def test_prepared_parents_use_floored_std_for_normalization_only():
    parent = torch.zeros(2, 1, 5, 5)
    parent[0] = torch.arange(25).reshape(1, 5, 5) * 1e-10
    model = PatchRefiner()
    prepared = prepare_parent(parent, *patch_std_mean(parent))
    eps = torch.finfo(parent.dtype).eps
    expected = torch.asinh(2 * (parent - prepared.mean[..., None, None]) / eps)
    torch.testing.assert_close(prepared.normalized, expected)
    torch.testing.assert_close(prepared.log_std.exp(), torch.full((2, 1), eps), atol=0, rtol=1e-5)
    noise = torch.randn(2, *model.noise_shape)
    output, _ = model.forward_prepared(prepared, noise)
    torch.testing.assert_close(output, model(parent, prepared.mean, noise))
    torch.testing.assert_close(F.avg_pool2d(output, 2), parent, rtol=1e-5, atol=1e-16)


def test_critic_uses_standardized_patches_and_mean_log_std_context():
    torch.manual_seed(5)
    critic = PatchCritic()
    candidate = torch.randn(3, 1, 10, 10, requires_grad=True)
    parent = torch.randn(3, 1, 5, 5, requires_grad=True)
    normalized, mean, log_std = normalize_patch(candidate)
    coarse = prepare_parent(parent, *patch_std_mean(parent))
    seen = []
    handle = critic.first.register_forward_pre_hook(lambda module, args: seen.append(args))
    scores = critic(normalized, coarse.normalized, mean, log_std, coarse.mean, coarse.log_std)
    handle.remove()
    inputs, context = seen[0]
    torch.testing.assert_close(inputs[:, :1], normalized)
    torch.testing.assert_close(inputs[:, 1:], expand_parent(coarse.normalized))
    torch.testing.assert_close(context, torch.cat((mean, log_std, coarse.mean, coarse.log_std), dim=1))
    assert scores.shape == (3, 1)
    gradients = torch.autograd.grad(scores.sum(), (candidate, parent, mean, log_std, coarse.mean, coarse.log_std))
    assert all(torch.isfinite(value).all() and value.abs().sum() > 0 for value in gradients)
