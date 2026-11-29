import pytest
import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.models import (
    PatchRefiner, PatchCritic, center_blocks, expand_parent, patch_std, prepare_parent,
)


def test_parent_conservation_noise_and_mean_conditioning():
    torch.manual_seed(3)
    model = PatchRefiner().eval()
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
    model = PatchRefiner().eval()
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
    normalized = (parent - mean[..., None, None]) / std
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
    model = PatchRefiner().eval()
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

@pytest.mark.parametrize("z_level", range(1, 11))
def test_all_zoom_levels_produce_residuals_and_scores(z_level):
    model = PatchRefiner(z_level, residual_vs=1.7, residual_vh=2.1)
    critic = PatchCritic(model.patch_size)
    size = model.parent_size
    parent = torch.randn(2, 1, size, size)
    prepared = prepare_parent(parent, *patch_std_mean(parent))
    noise = torch.randn(2, *model.noise_shape)
    output, residual, block_means = model.forward_prepared(prepared, noise)
    assert residual.shape == output.shape == (2, 1, 2 * size, 2 * size)
    assert block_means.shape == parent.shape
    assert critic(residual, prepared.normalized, prepared.mean, prepared.log_std).shape == (2, 1)
    torch.testing.assert_close(F.avg_pool2d(output, 2), parent, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(model.eval()(parent, prepared.mean, noise), output)


def test_calibrated_response_precedes_block_projection_and_unstandardization():
    class FixedPrediction(nn.Module):
        def forward(self, features):
            raw = torch.tensor([[0., 0.7], [1.2, -0.3]], device=features.device)
            return raw.repeat(5, 5)[None, None].expand(len(features), -1, -1, -1)

    model = PatchRefiner(residual_vs=1.5, residual_vh=3.0)
    model.network = FixedPrediction()
    parent = torch.arange(25.).reshape(1, 1, 5, 5) / 10
    raw = model.network(parent)
    output, normalized_residual, block_means = model(parent, parent.mean((2, 3)), torch.randn(1, *model.noise_shape))
    uncorrected = torch.sinh(raw / 1.5) / 3.0
    expected_means = F.avg_pool2d(uncorrected, 2)
    projected = uncorrected - expand_parent(expected_means)
    expected = expand_parent(parent) + projected * patch_std(parent)
    torch.testing.assert_close(block_means, expected_means)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(normalized_residual, 1.5 * torch.asinh(3 * projected))
    torch.testing.assert_close(F.avg_pool2d(output, 2), parent)
    centered_raw, _ = center_blocks(raw)
    assert not torch.allclose(output, expand_parent(parent) + centered_raw * patch_std(parent))


def test_prepared_parents_keep_tiny_nonzero_std_and_handle_exactly_flat_inputs():
    parent = torch.zeros(2, 1, 5, 5)
    parent[0] = torch.arange(25).reshape(1, 5, 5) * 1e-10
    model = PatchRefiner().eval()
    prepared = prepare_parent(parent, *patch_std_mean(parent))
    eps = torch.finfo(parent.dtype).eps
    expected = (parent[:1] - prepared.mean[:1, ..., None, None]) / prepared.std[:1]
    torch.testing.assert_close(prepared.normalized[:1], expected)
    assert not prepared.normalized[1].any()
    torch.testing.assert_close(prepared.log_std.exp(), torch.tensor([[prepared.std[0].item()], [eps]]),
                               atol=0, rtol=1e-5)
    noise = torch.randn(2, *model.noise_shape)
    output = model.forward_prepared(prepared, noise)
    torch.testing.assert_close(output, model(parent, prepared.mean, noise))
    torch.testing.assert_close(F.avg_pool2d(output, 2), parent, rtol=1e-5, atol=1e-16)


def test_critic_uses_si_residuals_and_parent_context():
    torch.manual_seed(5)
    critic = PatchCritic()
    residual = torch.randn(3, 1, 10, 10, requires_grad=True)
    structure = torch.randn(3, 1, 5, 5, requires_grad=True)
    mean, log_std = (torch.randn(3, 1, requires_grad=True) for _ in range(2))
    seen = []
    handle = critic.first.register_forward_pre_hook(lambda module, args: seen.append(args))
    scores = critic(residual, structure, mean, log_std)
    handle.remove()
    inputs, context = seen[0]
    torch.testing.assert_close(inputs[:, :1], residual)
    torch.testing.assert_close(inputs[:, 1:], expand_parent(structure))
    torch.testing.assert_close(context, torch.cat((mean, log_std), dim=1))
    assert scores.shape == (3, 1)
    gradients = torch.autograd.grad(scores.sum(), (residual, structure, mean, log_std))
    assert all(torch.isfinite(value).all() and value.abs().sum() > 0 for value in gradients)
