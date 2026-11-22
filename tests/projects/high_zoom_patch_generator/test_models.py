import torch
from torch.nn import functional as F

from terrain_higan.projects.high_zoom_patch_generator.data import random_crops
from terrain_higan.projects.high_zoom_patch_generator.models import (
    HighZoomGenerator, CoarseCritic, DetailCritic, centered_patch_inputs, detail_inputs,
    normalize_deviation, denormalize_deviation, expand_parent,
)


def test_halo_tile_consistency_and_mean_conditioning():
    torch.manual_seed(5)
    model = HighZoomGenerator()
    noise = torch.randn(1, 1, 50, 52)
    mean = torch.tensor([[0.25]])
    whole = model(noise, mean)
    tile = model(noise[..., 7:41, 9:43], mean)
    assert whole.shape == (1, 1, 34, 36)
    assert tile.shape == (1, 1, 18, 18)
    torch.testing.assert_close(tile, whole[..., 7:25, 9:27])
    shifted = model(noise, mean + 1)
    assert (shifted.mean() - whole.mean()).item() > 0.5


def test_output_has_only_its_17_by_17_noise_context():
    model = HighZoomGenerator()
    noise = torch.randn(1, 1, 34, 34, requires_grad=True)
    output = model(noise, torch.zeros(1, 1))
    gradient, = torch.autograd.grad(output[0, 0, 4, 5], noise)
    outside = gradient.clone()
    outside[..., 4:21, 5:22] = 0
    assert outside.count_nonzero() == 0
    assert gradient[..., 4:21, 5:22].abs().sum() > 0


def test_learned_sinh_and_output_scales_receive_gradients():
    model = HighZoomGenerator()
    with torch.no_grad():
        model.sinh_scale.fill_(-0.7)
        model.output_scale.fill_(0.4)
    noise, mean = torch.randn(2, 1, 34, 34), torch.tensor([[0.25], [-0.5]])
    terrain, raw = model.forward_with_raw(noise, mean)
    expected = mean[:, :, None, None] + model.output_scale.exp() * torch.sinh(raw * model.sinh_scale.exp())
    torch.testing.assert_close(terrain, expected)
    torch.testing.assert_close(model(noise, mean), terrain)
    gradients = torch.autograd.grad((terrain - mean[:, :, None, None]).square().mean(),
                                    (model.sinh_scale, model.output_scale))
    assert all(torch.isfinite(gradient) and gradient > 0 for gradient in gradients)
    with torch.no_grad():
        model.output_scale.add_(torch.log(torch.tensor(2.)))
        doubled, same_raw = model.forward_with_raw(noise, mean)
    torch.testing.assert_close(same_raw, raw)
    torch.testing.assert_close(doubled - mean[:, :, None, None], 2 * (terrain - mean[:, :, None, None]))


def test_mean_decoder_preserves_current_scale_values_without_updating_them():
    model = HighZoomGenerator().double()
    with torch.no_grad():
        model.sinh_scale.fill_(-0.7)
        model.output_scale.fill_(-1.3)
    means = torch.full((2, 1), 0.25, dtype=torch.float64)
    terrain, raw = model.forward_with_raw(torch.randn(2, 1, 34, 34, dtype=torch.float64), means)
    deviation = denormalize_deviation(raw, sinh_scale=model.sinh_scale.detach(), output_scale=model.output_scale.detach())
    torch.testing.assert_close(deviation, terrain - means[:, :, None, None])
    gradients = torch.autograd.grad(deviation.mean().square(),
                                    (model.final[-1].bias, model.sinh_scale, model.output_scale), allow_unused=True)
    assert torch.isfinite(gradients[0]).all() and gradients[0].abs().sum() > 0
    assert gradients[1:] == (None, None)


def test_random_crops_cover_edges_and_all_pixel_phases():
    rng = torch.Generator().manual_seed(19)
    maps = torch.arange(18 * 18.).reshape(1, 1, 18, 18).expand(4096, -1, -1, -1)
    patches, rows, columns = random_crops(maps, 10, generator=rng)
    assert set(zip(rows.tolist(), columns.tolist())) == {(r, c) for r in range(9) for c in range(9)}
    for index in (0, 100, 1000):
        torch.testing.assert_close(patches[index], maps[index, :, rows[index]:rows[index]+10, columns[index]:columns[index]+10])


def test_coarse_normalization_preserves_amplitude_and_gradients():
    critic = CoarseCritic()
    scales = dict(sinh_scale=torch.tensor(-0.7), output_scale=torch.tensor(-1.3))
    patches = torch.randn(4, 1, 5, 5, requires_grad=True)
    normalized, _ = centered_patch_inputs(patches, **scales)
    scaled, _ = centered_patch_inputs(patches * 2, **scales)
    assert scaled.abs().mean() > normalized.abs().mean()
    scores = critic(patches, **scales)
    assert scores.shape == (4, 1)
    scores.sum().backward()
    assert torch.isfinite(patches.grad).all() and patches.grad.abs().sum() > 0


def test_both_probe_patch_sizes_remove_the_linear_patch_mean():
    scales = dict(sinh_scale=torch.tensor(-0.7), output_scale=torch.tensor(-1.3))
    for size in (5, 10):
        patches = torch.linspace(-0.2, 0.2, size * size, dtype=torch.float64).reshape(1, 1, size, size)
        normalized, mean = centered_patch_inputs(patches, **scales)
        shifted, shifted_mean = centered_patch_inputs(patches + 7, **scales)
        torch.testing.assert_close(shifted, normalized)
        torch.testing.assert_close(shifted_mean - mean, torch.full_like(mean, 7))


def test_detail_critic_context_and_flat_inputs_are_finite():
    critic = DetailCritic()
    scales = dict(sinh_scale=torch.tensor(-0.7), output_scale=torch.tensor(-1.3))
    parent = torch.randn(3, 1, 5, 5)
    parent[0] = 0.25
    candidate = F.interpolate(parent, scale_factor=2, mode="nearest").clone().requires_grad_()
    scores = critic(candidate, parent, **scales)
    assert scores.shape == (3, 1) and torch.isfinite(scores).all()
    scores.sum().backward()
    assert torch.isfinite(candidate.grad).all()
    assert not torch.equal(critic(candidate.detach(), parent + 1, **scales), scores.detach())


def test_normalization_inverts_generator_transform_without_scale_gradients():
    raw = torch.linspace(-2, 2, 100, dtype=torch.float64).reshape(1, 1, 10, 10)
    sinh_scale = torch.tensor(-0.4, dtype=torch.float64, requires_grad=True)
    output_scale = torch.tensor(-1.2, dtype=torch.float64, requires_grad=True)
    deviation = (output_scale.exp() * torch.sinh(raw * sinh_scale.exp())).detach().requires_grad_()
    normalized = normalize_deviation(deviation, sinh_scale=sinh_scale, output_scale=output_scale)
    torch.testing.assert_close(normalized, raw)
    gradients = torch.autograd.grad(normalized.square().mean(), (deviation, sinh_scale, output_scale), allow_unused=True)
    assert torch.isfinite(gradients[0]).all() and gradients[0].abs().sum() > 0
    assert gradients[1:] == (None, None)


def test_inverse_scales_keep_generator_amplitude_gradients_live():
    model = HighZoomGenerator()
    mean = torch.zeros(2, 1)
    fields, raw = model.forward_with_raw(torch.randn(2, 1, 34, 34), mean)
    normalized = normalize_deviation(fields, sinh_scale=model.sinh_scale, output_scale=model.output_scale)
    torch.testing.assert_close(normalized, raw)
    gradients = torch.autograd.grad(normalized.square().mean(), (model.sinh_scale, model.output_scale))
    assert all(torch.isfinite(gradient) and gradient > 0 for gradient in gradients)


def test_detail_normalization_does_not_amplify_nearly_flat_parent_noise():
    parent = torch.arange(25., dtype=torch.float64).reshape(1, 1, 5, 5) * 1e-10
    parent = torch.cat((torch.zeros_like(parent), parent))
    residual = torch.linspace(-1e-6, 1e-6, 100, dtype=torch.float64).reshape(1, 1, 10, 10)
    residual = residual - expand_parent(F.avg_pool2d(residual, 2))
    scales = dict(sinh_scale=torch.tensor(0.), output_scale=torch.tensor(0.))
    normalized, context = detail_inputs(expand_parent(parent) + residual, parent, **scales)
    expected = normalize_deviation(residual, **scales)
    torch.testing.assert_close(normalized[:, :1], expected.expand(2, -1, -1, -1))
    assert normalized[:, :1].abs().max() <= 1e-6
    assert normalized[0, 1].count_nonzero() == 0
    assert torch.isfinite(context).all() and context[0, 1] == 0


def test_detail_gradient_preserves_block_means_and_detaches_parent_conditioning():
    torch.manual_seed(8)
    critic = DetailCritic().double()
    parent = torch.randn(3, 1, 5, 5, dtype=torch.float64, requires_grad=True)
    candidate = torch.randn(3, 1, 10, 10, dtype=torch.float64, requires_grad=True)
    scales = dict(sinh_scale=torch.tensor(-0.7), output_scale=torch.tensor(-1.3))
    scores = critic(candidate, parent, **scales)
    candidate_gradient, parent_gradient = torch.autograd.grad(scores.sum(), (candidate, parent), allow_unused=True)
    assert candidate_gradient.abs().sum() > 0 and parent_gradient is None
    torch.testing.assert_close(F.avg_pool2d(candidate_gradient, 2), torch.zeros_like(parent), atol=1e-12, rtol=0)
    # Adding any 2x2-constant component leaves fine residuals and scores fixed.
    shifted = candidate.detach() + expand_parent(torch.randn_like(parent))
    torch.testing.assert_close(critic(shifted, parent, **scales), scores)
