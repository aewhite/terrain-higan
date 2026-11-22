import torch

from terrain_higan.projects.high_zoom_patch_generator.losses import (
    conditional_mean_loss, standardize_projections,
)
from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss


def test_conditional_mean_loss_penalizes_bias_without_sampling_variance():
    bias = torch.tensor([[-0.2], [0.2]], dtype=torch.float64, requires_grad=True)
    amplitude = torch.tensor(3., dtype=torch.float64, requires_grad=True)
    # Enumerate all independent draws of two symmetric random variables at
    # each context. Opposite biases across contexts must not cancel.
    first = bias + amplitude * torch.tensor([-1., -1., 1., 1.])
    second = bias + amplitude * torch.tensor([-1., 1., -1., 1.])
    loss = conditional_mean_loss(first, second, divisor=1.)
    torch.testing.assert_close(loss, bias.square().mean())
    bias_grad, amplitude_grad = torch.autograd.grad(loss, (bias, amplitude))
    torch.testing.assert_close(bias_grad, bias.detach())
    torch.testing.assert_close(amplitude_grad, torch.zeros_like(amplitude))


def test_conditional_mean_loss_uses_reference_units_and_can_be_negative():
    first = torch.tensor([1., -2.], requires_grad=True)
    second = torch.tensor([-1., 1.], requires_grad=True)
    loss = conditional_mean_loss(first, second, divisor=0.5)
    torch.testing.assert_close(loss, (first * second).mean() / 0.5**2)
    assert loss < 0
    gradients = torch.autograd.grad(loss, (first, second))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_projection_loss_is_invariant_to_common_amplitude_and_sample_order():
    real = torch.tensor([[-2., -1.], [-1., 2.], [1., -2.], [2., 1.]])
    fake = (real * 0.1).flip(0)
    generated, reference = standardize_projections(fake, real)
    baseline = sorted_hyperplane_loss(generated, reference)
    assert baseline > 0.5
    scaled_fake, scaled_real = standardize_projections(fake * 0.01, real * 0.01)
    torch.testing.assert_close(sorted_hyperplane_loss(scaled_fake, scaled_real), baseline)
    same_fake, same_real = standardize_projections(real.flip(0), real)
    torch.testing.assert_close(sorted_hyperplane_loss(same_fake, same_real), torch.zeros(()))


def test_projection_standardization_keeps_real_stats_detached_and_flats_finite():
    real = torch.zeros(4, 2, requires_grad=True)
    fake = torch.full_like(real, 1e-5, requires_grad=True)
    generated, reference = standardize_projections(fake, real)
    loss = sorted_hyperplane_loss(generated, reference)
    fake_grad, real_grad = torch.autograd.grad(loss, (fake, real), allow_unused=True)
    assert torch.isfinite(loss) and torch.isfinite(fake_grad).all()
    assert fake_grad.abs().sum() > 0 and real_grad is None
    assert reference.count_nonzero() == 0
    same_fake, same_real = standardize_projections(real, real)
    torch.testing.assert_close(sorted_hyperplane_loss(same_fake, same_real), torch.zeros(()))


def test_projection_values_have_reference_zero_mean_unit_std_even_at_tiny_scales():
    reference = torch.tensor([[-2., 1.], [-1., 2.], [1., 3.], [2., 4.]]) * 1e-9
    generated = reference * 0.1 + 1e-8
    fake, real = standardize_projections(generated, reference)
    torch.testing.assert_close(real.mean(0), torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(real.std(0, correction=0), torch.ones(2))
    # Sharing reference statistics must preserve weak generated variation and
    # its mean offset, rather than force generated probes to match by definition.
    torch.testing.assert_close(fake.std(0, correction=0), torch.full((2,), 0.1))
    assert fake.mean().abs() > 1


def test_constant_nonzero_reference_projections_are_exactly_zero():
    reference = torch.full((256, 2), 0.12345678)
    generated, real = standardize_projections(reference, reference)
    assert generated.count_nonzero() == 0 and real.count_nonzero() == 0
