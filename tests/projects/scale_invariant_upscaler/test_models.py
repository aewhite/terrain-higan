import pytest
import torch
from torch.nn import functional as F

from terrain_higan.models.patch_critic import CRITIC_LAYER_SPECS_BY_PATCH_SIZE
from terrain_higan.projects.scale_invariant_upscaler.models import (
    ScaleInvariantUpscaler, PatchCritic, upscale_input_map_2x,
    center_residual_blocks, model_space_residuals, normalize_patches, residual_output_scale, normalize_residual_inputs,
)
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes, sorted_hyperplane_loss


def test_normalization_and_flat_gradients():
    patches = torch.randn(4, 1, 5, 5)
    patches[0] = 0
    patches[1] *= 1e-14
    patches.requires_grad_()
    normalized, mean = normalize_patches(patches, 3.)
    torch.testing.assert_close(normalized[0], torch.zeros_like(normalized[0]))
    torch.testing.assert_close(normalized[1], (patches[1] - mean[1]) * 3)
    torch.testing.assert_close(normalized, torch.asinh((patches - mean) * 3))
    (normalized.square().mean() + mean.mean()).backward()
    assert torch.isfinite(patches.grad).all()


def test_generator_context_exposes_only_mean():
    model = ScaleInvariantUpscaler().double()
    pattern = torch.arange(25, dtype=torch.float64).reshape(1, 1, 5, 5)
    pattern = (pattern - pattern.mean()) / pattern.std(correction=0)
    patches = 1 + pattern * torch.tensor([0.01, 0.5], dtype=torch.float64)[:, None, None, None]
    seen = []
    handle = model.context_encoder_first.register_forward_pre_hook(lambda module, args: seen.append(args))
    try:
        model(patches, torch.zeros(2, 1, 15, 15, dtype=torch.float64), torch.tensor([10, 10]))
    finally:
        handle.remove()
    transformed = torch.asinh((patches - patches.mean((-2, -1), keepdim=True)) * model.patch_scale)
    torch.testing.assert_close(seen[0][0][:, :1], transformed)
    torch.testing.assert_close(seen[0][1], patches.mean((-2, -1)))
    assert seen[0][1].shape == (2, 1)


def test_zoom_does_not_enter_learned_layers_for_identical_normalized_inputs():
    model = ScaleInvariantUpscaler().double()
    levels = torch.tensor([8, 9, 10])
    scales = model.patch_scales(levels)
    pattern = torch.arange(25, dtype=torch.float64).reshape(1, 1, 5, 5) - 12
    inputs = pattern / scales
    noise = torch.randn(1, *model.noise_shape, dtype=torch.float64).repeat(3, 1, 1, 1)
    output, residuals = model.forward_with_residuals(inputs, noise, levels)
    for row in (1, 2):
        torch.testing.assert_close(residuals[row], residuals[0])
    torch.testing.assert_close(F.avg_pool2d(output, 2), inputs)


def test_loss_transform_matches_map_critic_and_softens_extreme_residual_gradients():
    from terrain_higan.etopo.normalization import asinh_patch_deviations
    detail = torch.tensor([[-1., 1.], [1., -1.]]).repeat(5, 5)[None, None]
    gradients = []
    for amplitude in (1., 117.):
        residuals = (detail * amplitude).requires_grad_()
        transformed = normalize_residual_inputs(residuals)
        torch.testing.assert_close(transformed, asinh_patch_deviations(residuals, 1.)[0])
        transformed.square().mean().backward()
        assert torch.isfinite(residuals.grad).all()
        assert (residuals.grad != 0).all()
        gradients.append(residuals.grad.abs().mean())
    assert gradients[1] < gradients[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nearest_baseline_preserves_parent_values_means_and_gradients(dtype):
    inputs = torch.randn(3, 1, 5, 5, dtype=dtype)
    inputs[0] = 0.25
    inputs[1] *= 1e-14
    inputs.requires_grad_()
    baseline = upscale_input_map_2x(inputs)
    torch.testing.assert_close(F.avg_pool2d(baseline, 2), inputs)
    torch.testing.assert_close(baseline[0], torch.full_like(baseline[0], 0.25))
    torch.testing.assert_close(baseline, inputs.repeat_interleave(2, -2).repeat_interleave(2, -1), rtol=0, atol=0)
    baseline.sum().backward()
    torch.testing.assert_close(inputs.grad, torch.full_like(inputs, 4))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_block_centering_preserves_detail_and_penalizes_uncorrected_means(dtype):
    detail = torch.tensor([[-3., 1.], [0., 2.]], dtype=dtype).repeat(5, 5)[None, None]
    offsets = torch.arange(25, dtype=dtype).reshape(1, 1, 5, 5) / 4
    raw = (detail + offsets.repeat_interleave(2, -2).repeat_interleave(2, -1)).requires_grad_()
    corrected, block_means = center_residual_blocks(raw)
    torch.testing.assert_close(corrected, detail)
    torch.testing.assert_close(F.avg_pool2d(corrected, 2), torch.zeros_like(offsets))
    torch.testing.assert_close(block_means, offsets)
    block_means.square().mean().backward()
    expected_gradient = (offsets / (2 * offsets.numel())).repeat_interleave(2, -2).repeat_interleave(2, -1)
    torch.testing.assert_close(raw.grad, expected_gradient)
    assert raw.grad.abs().sum() > 0


def test_reconstruction_and_patch_only_output():
    generator = ScaleInvariantUpscaler()
    inputs, noise = torch.randn(3, 1, 5, 5), torch.randn(3, 1, 15, 15)
    normalized, mean = normalize_patches(inputs, generator.patch_scale)
    residual = generator.predict_residuals(normalized, mean, noise)
    training_output, training_residual = generator.forward_with_residuals(inputs, noise, torch.full((len(inputs),), generator.z_level, device=inputs.device))
    torch.testing.assert_close(training_residual, residual)
    expected = upscale_input_map_2x(inputs) + residual / generator.residual_divisor / generator.patch_scale
    torch.testing.assert_close(training_output, expected)
    for training in (True, False):
        generator.train(training)
        result = generator(inputs, noise, torch.full((len(inputs),), generator.z_level, device=inputs.device))
        assert result.shape == (3, 1, 10, 10)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(result.mean((2, 3)), inputs.mean((2, 3)))
        torch.testing.assert_close(F.avg_pool2d(result, 2), inputs)
    # A constant decoder offset must be removed, not shift reconstructed elevations.
    with torch.no_grad():
        generator.decoder_tail[-1].weight.zero_()
        generator.decoder_tail[-1].bias.fill_(3)
    torch.testing.assert_close(generator(inputs, noise, torch.full((len(inputs),), generator.z_level, device=inputs.device)), upscale_input_map_2x(inputs))


@pytest.mark.parametrize("amplitude", [0., 0.5, 3.])
def test_centered_residuals_preserve_sum_but_allow_free_standard_deviation(amplitude):
    model = ScaleInvariantUpscaler().double()
    inputs, noise = torch.randn(3, 1, 5, 5, dtype=torch.float64), torch.randn(3, 1, 15, 15, dtype=torch.float64)
    pattern = torch.ones(1, 1, 10, 10, dtype=torch.float64)
    pattern[..., ::2, :] = -1
    # Every parent block has a different offset, not merely a patch-wide offset.
    offsets = torch.arange(75, dtype=torch.float64).reshape(3, 1, 5, 5) / 5
    offsets = offsets.repeat_interleave(2, -2).repeat_interleave(2, -1)
    handle = model.decoder_tail.register_forward_hook(lambda module, args, result: offsets + amplitude * pattern)
    try:
        output, residuals = model.forward_with_residuals(inputs, noise, torch.full((len(inputs),), model.z_level, device=inputs.device))
    finally:
        handle.remove()
    torch.testing.assert_close(residuals.sum((2, 3)), torch.zeros(3, 1, dtype=torch.float64), atol=1e-12, rtol=0)
    torch.testing.assert_close(residuals.std((2, 3), correction=0),
                               torch.full((3, 1), amplitude, dtype=torch.float64))
    torch.testing.assert_close(output.sum((2, 3)), 4 * inputs.sum((2, 3)))
    torch.testing.assert_close(F.avg_pool2d(residuals, 2), torch.zeros_like(inputs), atol=1e-12, rtol=0)
    torch.testing.assert_close(F.avg_pool2d(output, 2), inputs)
    expected = upscale_input_map_2x(inputs) + amplitude / model.residual_divisor * pattern / model.patch_scale
    torch.testing.assert_close(output, expected)


def test_residual_output_scale_fits_asinh_divisor_and_supports_scalar_and_tensor_levels():
    levels = torch.tensor([7., 8., 9., 10.], dtype=torch.float64)
    observed = torch.tensor([0.348172145546069, 0.3312148972529685,
                             0.29748886313080636, 0.2751758413736014], dtype=torch.float64)
    scales = residual_output_scale(levels)
    torch.testing.assert_close(scales, observed, rtol=0.03, atol=0)
    for level, scale in zip(levels.tolist(), scales.tolist()):
        assert residual_output_scale(level) == pytest.approx(scale)
    # Explicit coefficients allow a separately measured residual calibration.
    torch.testing.assert_close(residual_output_scale(levels, log_slope=-0.5, log_intercept=2),
                               (-0.5 * levels + 2).exp())


@pytest.mark.parametrize("z_level", [9, 10])
def test_zoom_divisor_scales_reconstruction_and_diagnostic_residuals(z_level):
    divisor = 1 / residual_output_scale(z_level)
    model = ScaleInvariantUpscaler(z_level=z_level).double()
    assert model.residual_divisor == pytest.approx(divisor)
    assert model.architecture["z_level"] == z_level
    inputs = torch.randn(2, 1, 5, 5, dtype=torch.float64)
    noise = torch.randn(2, 1, 15, 15, dtype=torch.float64)
    pattern = torch.tensor([[-1., 1.], [2., -2.]], dtype=torch.float64).repeat(5, 5)[None, None]
    handle = model.decoder_tail.register_forward_hook(lambda module, args, output: pattern.expand_as(output) + 7)
    try:
        output, residuals = model.forward_with_residuals(inputs, noise, torch.full((len(inputs),), model.z_level, device=inputs.device))
    finally:
        handle.remove()
    expected = pattern.expand_as(output)
    torch.testing.assert_close(residuals, expected)
    torch.testing.assert_close(output, upscale_input_map_2x(inputs)
                               + expected / divisor / model.patch_scale)
    torch.testing.assert_close(output.mean((2, 3)), inputs.mean((2, 3)))


def test_mixed_levels_use_each_zooms_input_and_residual_scales():
    model = ScaleInvariantUpscaler(z_level=10).double()
    inputs = torch.randn(1, 1, 5, 5, dtype=torch.float64).repeat(3, 1, 1, 1)
    noise = torch.randn(1, 1, 15, 15, dtype=torch.float64).repeat(3, 1, 1, 1)
    levels = torch.tensor([8, 9, 10])
    output, residuals, means = model.forward_for_training(inputs, noise, levels)
    expected_divisors = torch.tensor([
        1 / residual_output_scale(z) for z in (8, 9, 10)
    ], dtype=torch.float64).reshape(3, 1, 1, 1)
    torch.testing.assert_close(model.residual_divisors(levels), expected_divisors)
    baseline = upscale_input_map_2x(inputs)
    torch.testing.assert_close(output, baseline + residuals / expected_divisors / model.patch_scales(levels))
    torch.testing.assert_close(model(inputs, noise, levels), output)
    for row, z in enumerate((8, 9, 10)):
        single = ScaleInvariantUpscaler(z_level=z).double()
        single.load_state_dict(model.state_dict())
        torch.testing.assert_close(single(inputs[row:row+1], noise[row:row+1], levels[row:row+1]), output[row:row+1])


def test_fixed_mean_scale_behavior_and_flat_reconstruction():
    model = ScaleInvariantUpscaler()
    inputs = torch.randn(2, 1, 5, 5)
    inputs -= inputs.mean((2, 3), keepdim=True)
    noise = torch.randn(2, 1, 15, 15)
    flat = torch.full_like(inputs, 0.25)
    result = model(flat, noise, torch.full((len(flat),), model.z_level))
    torch.testing.assert_close(F.avg_pool2d(result, 2), flat)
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


def test_critic_gradients_reach_raw_residuals_directly():
    model, critic = ScaleInvariantUpscaler(), PatchCritic()
    inputs, noise = torch.randn(4, 1, 5, 5), torch.randn(4, 1, 15, 15)
    _, residuals = model.forward_with_residuals(inputs, noise, torch.full((len(inputs),), model.z_level, device=inputs.device))
    residuals.retain_grad()
    normalized, mean = normalize_patches(inputs)
    real = torch.randn_like(residuals)
    critic(torch.cat((real, residuals), dim=1), upscale_input_map_2x(normalized), mean).sum().backward()
    assert residuals.grad.abs().sum() > 0
    assert model.decoder_tail[-1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_real_residuals_invert_the_same_base_and_zoom_scales():
    targets = torch.randn(4, 1, 10, 10, dtype=torch.float64)
    inputs = F.avg_pool2d(targets, 2)
    model = ScaleInvariantUpscaler(z_level=9)
    residuals = model_space_residuals(targets, inputs, model.residual_divisor, patch_scale=model.patch_scale)
    base = upscale_input_map_2x(inputs)
    torch.testing.assert_close(base + residuals / model.residual_divisor / model.patch_scale, targets)
    torch.testing.assert_close(F.avg_pool2d(residuals, 2), torch.zeros_like(inputs), atol=1e-12, rtol=0)
    torch.testing.assert_close(model_space_residuals(targets * 3, inputs * 3, model.residual_divisor, patch_scale=model.patch_scale), residuals * 3)
    for amplitude in (0., 1e-14):
        tiny_targets = targets * amplitude
        tiny_inputs = F.avg_pool2d(tiny_targets, 2)
        tiny_residuals = model_space_residuals(tiny_targets, tiny_inputs, model.residual_divisor, patch_scale=model.patch_scale)
        assert torch.isfinite(tiny_residuals).all()


def test_real_target_block_centering_removes_low_relief_roundoff():
    targets = torch.full((2, 1, 10, 10), 2.)
    targets += torch.randn_like(targets) * 1e-5
    inputs = F.avg_pool2d(targets, 2)
    residuals = model_space_residuals(targets, inputs, 40., patch_scale=2.)
    torch.testing.assert_close(F.avg_pool2d(residuals, 2), torch.zeros_like(inputs), atol=1e-5, rtol=0)
    torch.testing.assert_close(residuals.mean((2, 3)), torch.zeros(2, 1), atol=1e-5, rtol=0)


def test_fixed_scale_keeps_flat_parent_targets_finite_and_reconstructable():
    targets = torch.tensor([[-1., 1.], [1., -1.]], dtype=torch.float64).repeat(5, 5)[None, None]
    inputs = F.avg_pool2d(targets, 2)
    assert inputs.std(correction=0) == 0
    model = ScaleInvariantUpscaler().double()
    residuals = model_space_residuals(targets, inputs, model.residual_divisor, patch_scale=model.patch_scale)
    expected = targets * model.patch_scale * model.residual_divisor
    torch.testing.assert_close(residuals, expected)
    torch.testing.assert_close(residuals / model.residual_divisor / model.patch_scale, targets)
    tiny = targets * 1e-14
    torch.testing.assert_close(model_space_residuals(tiny, inputs, model.residual_divisor,
                                                    patch_scale=model.patch_scale), expected * 1e-14)


def test_hyperplanes_match_rank_distributions_and_keep_flat_gradients_finite():
    probes = RandomHyperplanes(patch_size=10)
    real = normalize_patches(torch.randn(4, 1, 10, 10))[0]
    probes.refresh()
    scores = probes(real)
    assert sorted_hyperplane_loss(scores.flip(0), scores).item() == 0
    flat = torch.zeros_like(real, requires_grad=True)
    probes.refresh()
    probes(flat).square().mean().backward()
    assert torch.isfinite(flat.grad).all()


def test_hyperplanes_use_raw_projections_even_when_real_scores_have_zero_variance():
    probes = RandomHyperplanes(patch_size=10)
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
    output, residuals, block_means = model.forward_for_training(patches, noise, torch.full((len(patches),), model.z_level))
    for handle in handles:
        handle.remove()
    assert calls == [model.context_encoder, model.decoder_tail]
    assert residuals.requires_grad
    assert block_means.requires_grad
    assert block_means.shape == patches.shape
    torch.testing.assert_close(residuals.mean((2, 3)), torch.zeros(3, 1), atol=1e-7, rtol=0)
    model.eval()
    torch.testing.assert_close(model(patches, noise, torch.full((len(patches),), model.z_level)), output)


@pytest.mark.parametrize("layer_specs", [None, "c7/k2/s2/d2 c1/k4"])
def test_critic_uses_only_mean_context_with_finite_gradients(monkeypatch, layer_specs):
    if layer_specs is not None:
        monkeypatch.setitem(CRITIC_LAYER_SPECS_BY_PATCH_SIZE, 10, layer_specs)
    critic = PatchCritic()
    if layer_specs is not None:
        assert critic.first.conv.out_channels == 7
        assert critic.first.conv.kernel_size == (2, 2)
        assert critic.first.conv.stride == (2, 2)
        assert critic.first.conv.dilation == (2, 2)
    patches = torch.randn(6, 2, 10, 10, requires_grad=True)
    base = torch.randn(6, 1, 10, 10)
    means = torch.arange(6.).reshape(6, 1).requires_grad_()
    captured = []

    def capture(module, inputs):
        torch.testing.assert_close(inputs[0], torch.cat((patches, base), dim=1))
        captured.append(inputs[1])

    handle = critic.first.register_forward_pre_hook(capture)
    try:
        scores = critic(patches, base, means)
        scores.sum().backward()
    finally:
        handle.remove()
    torch.testing.assert_close(captured[0], means)
    assert captured[0].shape == (6, 1)
    assert scores.shape == (6, 1)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(means.grad).all()
    assert torch.isfinite(patches.grad).all()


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
