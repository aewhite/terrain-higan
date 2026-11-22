"""Stable DCT scale restoration, original-unit flooring, and batch preservation."""
import numpy as np
import torch

from terrain_higan.etopo.dct_scaling import dct_basis
from terrain_higan.projects.z10_patch_converter.losses import DCTMeanLoss
from terrain_higan.projects.z10_patch_converter.spectral import (
    MAGNITUDE_FLOOR, patch_dct_log_magnitudes, patch_dct_smooth_log_magnitudes,
)


def test_restored_logs_and_gradients_match_direct_dct_in_original_units():
    basis = torch.tensor(dct_basis(), dtype=torch.float64)
    rng = np.random.default_rng(3)
    patches = torch.tensor(rng.normal(size=(3, 1, 10, 10)) * 1e-8,
                           dtype=torch.float64, requires_grad=True)
    centered = patches[:, 0] - patches[:, 0].mean((-2, -1), keepdim=True)
    coefficients = basis @ centered @ basis.T
    expected = coefficients.flatten(1)[:, 1:].abs().clamp_min(MAGNITUDE_FLOOR).log()
    actual = patch_dct_log_magnitudes(patches, basis)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    actual_grad = torch.autograd.grad(actual.sum(), patches, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.sum(), patches)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-3, rtol=1e-9)
    assert torch.isfinite(actual_grad).all()


def test_small_amplitudes_recover_log_scale_without_renormalizing_targets():
    basis = torch.tensor(dct_basis(), dtype=torch.float64)
    coefficients = torch.linspace(0.5, 1.5, 100, dtype=torch.float64).reshape(1, 10, 10)
    coefficients[:, 0, 0] = 0
    patches = (basis.T @ coefficients @ basis)[:, None]
    original = patch_dct_log_magnitudes(patches, basis)
    small = patch_dct_log_magnitudes(patches * 1e-10, basis)
    torch.testing.assert_close(small, original + np.log(1e-10), atol=1e-12, rtol=1e-12)


def test_floor_remains_in_original_units_and_zero_coefficients_have_finite_gradients():
    basis = torch.tensor(dct_basis(), dtype=torch.float64)
    coefficients = torch.ones(1, 10, 10, dtype=torch.float64) * 1e-8
    coefficients[:, 0, 0] = 0
    coefficients[:, 0, 1] = 0
    coefficients[:, 0, 2] = MAGNITUDE_FLOOR / 10
    patches = ((basis.T @ coefficients @ basis)[:, None]).requires_grad_()
    logs = patch_dct_log_magnitudes(patches, basis)
    torch.testing.assert_close(logs[0, :2], torch.full((2,), np.log(MAGNITUDE_FLOOR), dtype=torch.float64))
    torch.testing.assert_close(logs[0, 2:], torch.full((97,), np.log(1e-8), dtype=torch.float64))
    logs.sum().backward()
    assert torch.isfinite(patches.grad).all()


def test_loss_keeps_constant_and_subthreshold_outputs_in_batch_mean_and_gradients():
    torch.manual_seed(3)
    valid = torch.randn(2, 1, 10, 10, dtype=torch.float64) * 1e-8
    basis = torch.tensor(dct_basis(), dtype=torch.float64)
    coefficients = torch.zeros(1, 10, 10, dtype=torch.float64)
    coefficients[:, 0, 1] = 5e-12
    tiny = (basis.T @ coefficients @ basis)[:, None]
    assert tiny.std(correction=0) < 1e-12
    constant = torch.zeros_like(tiny)
    mixed = torch.cat((constant, tiny, valid)).requires_grad_()
    criterion = DCTMeanLoss(torch.zeros(99), torch.full((99,), 1e-15))
    per_patch = patch_dct_smooth_log_magnitudes(mixed, criterion.basis, criterion.epsilon)
    assert per_patch.shape == (4, 99)
    torch.testing.assert_close(per_patch[0], criterion.epsilon.log())
    loss, actual = criterion(mixed)
    torch.testing.assert_close(actual, per_patch.mean(dim=0))
    assert not torch.allclose(actual, criterion.log_means(valid))
    loss.backward()
    assert torch.isfinite(mixed.grad).all()
    assert mixed.grad[1].abs().sum() > 0
    assert mixed.grad[2:].abs().sum() > 0
    constant_loss, constant_means = criterion(constant)
    assert torch.isfinite(constant_loss) and constant_loss > 0
    torch.testing.assert_close(constant_means, per_patch[0].detach())


def test_smooth_log_has_continuous_bounded_coefficient_gradients_near_zero():
    basis = torch.tensor(dct_basis(), dtype=torch.float64)
    epsilon = torch.full((99,), 0.02, dtype=torch.float64)
    coefficients = torch.ones(1, 10, 10, dtype=torch.float64)
    coefficients[:, 0, 0] = 0
    coefficients[0, 0, 1:6] = torch.tensor([0., -2e-5, 2e-5, -0.02, 0.02], dtype=torch.float64)
    coefficients.requires_grad_()
    patches = (basis.T @ coefficients @ basis)[:, None]
    logs = patch_dct_smooth_log_magnitudes(patches, basis, epsilon)
    logs.sum().backward()
    selected = coefficients.detach().flatten(1)[:, 1:]
    expected = selected / (selected.square() + epsilon.square())
    torch.testing.assert_close(coefficients.grad.flatten(1)[:, 1:], expected, atol=1e-10, rtol=1e-10)
    assert coefficients.grad.abs().max() <= 25 + 1e-10
    assert torch.isfinite(coefficients.grad).all()
