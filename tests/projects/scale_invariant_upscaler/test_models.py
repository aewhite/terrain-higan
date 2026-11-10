import math

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.projects.scale_invariant_upscaler.models import (
    ScaleInvariantUpscaler, PatchCritic, PatchHyperplanes, normalize_patches, parent_mean_loss,
)
from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss


def test_normalization_and_flat_gradients():
    patches = torch.randn(4, 1, 5, 5)
    patches[0] = 0
    patches[1] *= 1e-14
    patches.requires_grad_()
    normalized, mean, std = normalize_patches(patches)
    torch.testing.assert_close(normalized[0], torch.zeros_like(normalized[0]))
    torch.testing.assert_close(normalized[1], (patches[1] - mean[1]) / 1e-12)
    torch.testing.assert_close(normalized[2:].mean((2, 3)), torch.zeros(2, 1), atol=1e-6, rtol=0)
    torch.testing.assert_close(normalized[2:].std((2, 3), correction=0), torch.ones(2, 1))
    (normalized.square().mean() + std.mean() + mean.mean()).backward()
    assert torch.isfinite(patches.grad).all()


def test_reconstruction_and_patch_only_output():
    generator = ScaleInvariantUpscaler()
    inputs, noise = torch.randn(3, 1, 5, 5), torch.randn(3, 1, 15, 15)
    normalized, mean, std = normalize_patches(inputs)
    residual = generator.predict_residuals(normalized, mean, noise)
    training_output, training_residual = generator.forward_with_residuals(inputs, noise)
    torch.testing.assert_close(training_residual, residual)
    expected = F.interpolate(inputs, scale_factor=2, mode="nearest") + residual * std
    torch.testing.assert_close(training_output, expected)
    for training in (True, False):
        generator.train(training)
        result = generator(inputs, noise)
        assert result.shape == (3, 1, 10, 10)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(result.mean((2, 3)), inputs.mean((2, 3)))
    # A constant decoder offset must be removed, not shift reconstructed elevations.
    with torch.no_grad():
        generator.decoder_tail[-1].weight.zero_()
        generator.decoder_tail[-1].bias.fill_(3)
    torch.testing.assert_close(generator(inputs, noise), F.interpolate(inputs, scale_factor=2, mode="nearest"))


@pytest.mark.parametrize("amplitude", [0., 0.5, 3.])
def test_centered_residuals_preserve_sum_but_allow_free_standard_deviation(amplitude):
    model = ScaleInvariantUpscaler().double()
    inputs, noise = torch.randn(3, 1, 5, 5, dtype=torch.float64), torch.randn(3, 1, 15, 15, dtype=torch.float64)
    pattern = torch.ones(1, 1, 10, 10, dtype=torch.float64)
    pattern[..., ::2, :] = -1
    # This detail is orthogonal to the nearest-upsample baseline. Add different
    # offsets to ensure centering happens separately for each patch.
    offsets = torch.tensor([2., -4., 10.], dtype=torch.float64).reshape(3, 1, 1, 1)
    handle = model.decoder_tail.register_forward_hook(lambda module, args, result: offsets + amplitude * pattern)
    try:
        output, residuals = model.forward_with_residuals(inputs, noise)
    finally:
        handle.remove()
    torch.testing.assert_close(residuals.sum((2, 3)), torch.zeros(3, 1, dtype=torch.float64), atol=1e-12, rtol=0)
    torch.testing.assert_close(residuals.std((2, 3), correction=0), torch.full((3, 1), amplitude, dtype=torch.float64))
    torch.testing.assert_close(output.sum((2, 3)), 4 * inputs.sum((2, 3)))
    torch.testing.assert_close(output.std((2, 3), correction=0), inputs.std((2, 3), correction=0) * math.sqrt(1 + amplitude**2))


def test_fixed_mean_scale_behavior_and_flat_reconstruction():
    model = ScaleInvariantUpscaler()
    inputs = torch.randn(2, 1, 5, 5)
    inputs -= inputs.mean((2, 3), keepdim=True)
    noise = torch.randn(2, 1, 15, 15)
    torch.testing.assert_close(model(inputs * 3, noise), model(inputs, noise) * 3, atol=2e-6, rtol=1e-4)
    flat = torch.full_like(inputs, 0.25)
    result = model(flat, noise)
    torch.testing.assert_close(result, flat.repeat_interleave(2, -1).repeat_interleave(2, -2))
    result.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_packed_noise_context_encoder_and_coordinate_conditioned_decoder():
    model = ScaleInvariantUpscaler()
    normalized = torch.randn(2, 1, 5, 5)
    mean = torch.tensor([0.25, -0.5]).reshape(2, 1, 1, 1)
    noise = torch.arange(2 * 225, dtype=torch.float32).reshape(2, 1, 15, 15)
    captured = {}

    def capture_context(module, inputs):
        captured["context_input"], captured["mean"] = inputs

    def capture_encoded(module, inputs, output):
        captured["encoded"] = output

    def capture_decoder(module, inputs):
        captured["local"], captured["context"] = inputs

    handles = [model.context_encoder_first.register_forward_pre_hook(capture_context),
               model.context_encoder.register_forward_hook(capture_encoded),
               model.decoder_first.register_forward_pre_hook(capture_decoder)]
    try:
        residual = model.predict_residuals(normalized, mean, noise)
    finally:
        for handle in handles:
            handle.remove()
    assert captured["context_input"].shape == (2, 10, 5, 5)
    torch.testing.assert_close(captured["context_input"][:, :1], normalized)
    torch.testing.assert_close(captured["context_input"][:, 1:], F.pixel_unshuffle(noise, 3))
    # Packing is a permutation, retaining all 225 original noise samples.
    torch.testing.assert_close(F.pixel_shuffle(captured["context_input"][:, 1:], 3), noise)
    torch.testing.assert_close(captured["mean"], mean.flatten(1))
    assert captured["encoded"].shape == (2, 32, 1, 1)
    torch.testing.assert_close(captured["context"], captured["encoded"].flatten(1))
    assert captured["context"].shape == (2, 32)
    assert captured["local"].shape == (2, 4, 15, 15)
    torch.testing.assert_close(captured["local"][:, :1], F.interpolate(normalized, scale_factor=3, mode="nearest"))
    torch.testing.assert_close(captured["local"][:, 1:2], noise)
    torch.testing.assert_close(captured["local"][:, 2:], model.coordinates.expand(2, -1, -1, -1))
    axis = torch.linspace(-2, 2, 15)
    torch.testing.assert_close(model.coordinates[0, 0], axis[None].expand(15, -1))
    torch.testing.assert_close(model.coordinates[0, 1], axis[:, None].expand(-1, 15))
    assert residual.shape == (2, 1, 10, 10)


def test_gradients_through_actual_critic_std_context():
    model, critic = ScaleInvariantUpscaler(), PatchCritic()
    inputs, noise = torch.randn(4, 1, 5, 5), torch.randn(4, 1, 15, 15)
    normalized, mean, std = normalize_patches(model(inputs, noise))
    real_normalized, real_mean, real_std = normalize_patches(torch.randn(4, 1, 10, 10))
    # Isolate the std context: neither spatial input nor mean sends gradients.
    critic(torch.cat((real_normalized, normalized.detach()), dim=1),
           torch.cat((real_mean, mean.detach()), dim=1).flatten(1),
           torch.cat((real_std, std), dim=1).flatten(1)).sum().backward()
    assert model.decoder_tail[-1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_parent_loss_and_normalized_hyperplanes():
    inputs = torch.randn(4, 1, 5, 5, requires_grad=True)
    baseline = F.interpolate(inputs.detach(), scale_factor=2, mode="nearest").requires_grad_()
    assert parent_mean_loss(baseline, inputs).item() == 0
    output = baseline.detach().clone()
    output[..., :2, :2] += 1
    output.requires_grad_()
    parent_mean_loss(output, inputs).backward()
    assert output.grad.abs().sum() > 0
    assert inputs.grad is None
    probes = PatchHyperplanes()
    real = normalize_patches(torch.randn(4, 1, 10, 10))[0]
    probes.refresh()
    scores = probes(real)
    assert sorted_hyperplane_loss(scores.flip(0), scores).item() == 0
    flat = torch.zeros_like(real, requires_grad=True)
    probes.refresh()
    probes(flat).square().mean().backward()
    assert torch.isfinite(flat.grad).all()


def test_hyperplanes_use_raw_projections_even_when_real_scores_have_zero_variance():
    probes = PatchHyperplanes()
    probes.refresh()
    ramp = torch.linspace(-1, 1, 100).reshape(1, 1, 10, 10)
    real = normalize_patches(ramp.expand(32, -1, -1, -1))[0]
    generated = normalize_patches(torch.randn_like(real))[0].requires_grad_()
    real_scores, generated_scores = probes(real), probes(generated)
    expected_real = real.flatten(1) @ probes.directions.T
    expected_generated = generated.flatten(1) @ probes.directions.T
    torch.testing.assert_close(real_scores, expected_real)
    torch.testing.assert_close(generated_scores, expected_generated)
    torch.testing.assert_close(real_scores.std(0, correction=0), torch.zeros(16))
    torch.testing.assert_close(probes.directions.norm(dim=1), torch.ones(16))
    loss = sorted_hyperplane_loss(generated_scores, real_scores)
    torch.testing.assert_close(loss, F.mse_loss(expected_generated.sort(0).values, expected_real.sort(0).values))
    assert generated_scores.abs().max() <= 10 + 1e-5
    loss.backward()
    assert torch.isfinite(generated.grad).all()


def test_training_residual_diagnostics_use_one_forward():
    model = ScaleInvariantUpscaler()
    patches, noise = torch.randn(3, 1, 5, 5), torch.randn(3, *model.noise_shape)
    calls = []
    handles = [branch.register_forward_hook(lambda module, inputs, output: calls.append(module))
               for branch in (model.context_encoder, model.decoder_tail)]
    output, residuals = model.forward_with_residuals(patches, noise)
    for handle in handles:
        handle.remove()
    assert calls == [model.context_encoder, model.decoder_tail]
    assert residuals.requires_grad
    torch.testing.assert_close(residuals.mean((2, 3)), torch.zeros(3, 1), atol=1e-7, rtol=0)
    model.eval()
    torch.testing.assert_close(model(patches, noise), output)


def test_critic_uses_log_std_context_with_finite_flat_patch_values_and_gradients():
    from terrain_higan.projects.scale_invariant_upscaler.models import STD_EPSILON

    critic = PatchCritic()
    patches = torch.randn(3, 2, 10, 10)
    means = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    stds = torch.tensor([[0., 1e-20], [1e-12, 1e-9], [1., 2.]], requires_grad=True)
    captured = []

    def capture(module, inputs):
        captured.append(inputs[1])
        inputs[1].retain_grad()

    handle = critic.first.register_forward_pre_hook(capture)
    try:
        scores = critic(patches, means, stds)
        scores.sum().backward()
    finally:
        handle.remove()
    context = captured[0]
    torch.testing.assert_close(context[:, :2], means)
    torch.testing.assert_close(context[:, 2:], stds.clamp_min(STD_EPSILON).log())
    assert torch.isfinite(context).all() and torch.isfinite(scores).all()
    assert torch.isfinite(stds.grad).all()
    torch.testing.assert_close(stds.grad[0], torch.zeros(2))
    expected_gradient = torch.where(stds >= STD_EPSILON,
                                    context.grad[:, 2:] / stds.clamp_min(STD_EPSILON), 0.)
    torch.testing.assert_close(stds.grad, expected_gradient)


def test_parent_loss_uses_each_patch_std_and_is_scale_invariant():
    base = torch.linspace(-1, 1, 25, dtype=torch.float64).reshape(1, 1, 5, 5)
    scales = torch.tensor([1e-5, 1., 100.], dtype=torch.float64).reshape(3, 1, 1, 1)
    inputs = (base * scales).requires_grad_()
    std = inputs.detach().std((2, 3), correction=0, keepdim=True)
    parent_error = torch.zeros_like(inputs)
    parent_error[..., 0, 0] = 0.2
    parent_error[..., -1, -1] = -0.2
    output = F.interpolate(inputs.detach() + parent_error * std, scale_factor=2, mode="nearest").requires_grad_()
    loss = parent_mean_loss(output, inputs)
    torch.testing.assert_close(loss, torch.tensor(2 * 0.2**2 / 25, dtype=torch.float64))
    for row in range(3):
        torch.testing.assert_close(parent_mean_loss(output[row:row + 1], inputs[row:row + 1]), loss)
    torch.testing.assert_close(parent_mean_loss(output * 7, inputs * 7), loss)
    loss.backward()
    assert inputs.grad is None
    assert torch.isfinite(output.grad).all()
    assert (output.grad[..., :2, :2] > 0).all()
    assert (output.grad[..., -2:, -2:] < 0).all()


@pytest.mark.parametrize("variation", [0., 1e-14])
def test_parent_loss_std_floor_keeps_flat_and_nearly_flat_errors_and_gradients_finite(variation):
    from terrain_higan.projects.scale_invariant_upscaler.models import STD_EPSILON

    inputs = torch.zeros(2, 1, 5, 5, dtype=torch.float64)
    inputs[..., 0, 0] = variation
    inputs.requires_grad_()
    baseline = F.interpolate(inputs.detach(), scale_factor=2, mode="nearest")
    assert parent_mean_loss(baseline, inputs).item() == 0
    output = (baseline + 0.1 * STD_EPSILON).requires_grad_()
    loss = parent_mean_loss(output, inputs)
    torch.testing.assert_close(loss, torch.tensor(0.01, dtype=torch.float64))
    loss.backward()
    assert inputs.grad is None
    assert torch.isfinite(output.grad).all()


def test_context_encoder_uses_every_terrain_noise_and_intermediate_cell():
    model = ScaleInvariantUpscaler()
    modules = [model.context_encoder_first, model.context_encoder]
    terrain = torch.ones(1, 1, 5, 5, requires_grad=True)
    noise = torch.ones(1, 1, 15, 15, requires_grad=True)
    features, handles = [], []

    def capture(module, arguments, output):
        output.retain_grad()
        features.append(output)

    for root in modules:
        for layer in root.modules():
            if isinstance(layer, torch.nn.Conv2d):
                with torch.no_grad():
                    layer.weight.fill_(1.)
                    layer.bias.zero_()
                handles.append(layer.register_forward_hook(capture))
    with torch.no_grad():
        model.context_encoder_first.linear.weight.zero_()
        model.context_encoder_first.linear.bias.zero_()
    try:
        packed = torch.cat((terrain, model.noise_pack(noise)), dim=1)
        context = model.context_encoder(model.context_encoder_first(packed, torch.zeros(1, 1)))
        assert context.shape == (1, 32, 1, 1)
        context.sum().backward()
    finally:
        for handle in handles:
            handle.remove()
    # Positive unit weights eliminate cancellations: a zero gradient would mean
    # a cell was skipped by a stride, dilation, or an unconsumed edge.
    assert (terrain.grad > 0).all()
    assert (noise.grad > 0).all()
    for feature in features:
        assert torch.isfinite(feature.grad).all()
        assert (feature.grad > 0).all()


def test_generator_uses_valid_small_kernels_and_pointwise_channel_reductions():
    model = ScaleInvariantUpscaler()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            assert layer.padding == (0, 0)
            assert all(kernel in (1, 2, 3) for kernel in layer.kernel_size)
            assert all(value <= 2 for value in (*layer.stride, *layer.dilation))
            if layer.out_channels < layer.in_channels:
                assert layer.kernel_size == (1, 1)
                assert layer.in_channels <= 4 * layer.out_channels
