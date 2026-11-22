"""Geometry, normalization, context mixing, and differentiable DCT contracts."""
import numpy as np
import pytest
import torch
from torch import nn

from terrain_higan.etopo.dct_scaling import dct_basis
from terrain_higan.projects.z10_patch_converter.losses import DCTMeanLoss
from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.projects.z10_patch_converter.models import PatchConverter


def test_full_model_shapes_means_and_gradients():
    model = PatchConverter(3.0, 5.0)
    assert isinstance(model.context_conv, ContextAwareConv2d)
    assert isinstance(model.context_conv.activation, nn.LeakyReLU)
    assert not any(isinstance(module, nn.ReLU) for module in model.modules())
    # Positive hidden biases keep both narrow final features active in this test.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.weight.fill_(0.01)
                module.bias.fill_(0.1)
    shapes = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(lambda m, args, out, key=name: shapes.update({key: out.shape})))
    x = (torch.randn(2, 1, 10, 10) * 0.1 + 0.7).requires_grad_()
    output, difference = model(x)
    for handle in handles:
        handle.remove()
    assert output.shape == x.shape
    assert shapes["context_builder.0"] == (2, 128, 8, 8)
    assert shapes["context_builder.4"] == (2, 32, 1, 1)
    assert shapes["context_conv.conv"] == (2, 128, 17, 17)
    assert shapes["output_builder.0"] == (2, 64, 13, 13)
    assert shapes["output_builder.2"] == (2, 16, 10, 10)
    torch.testing.assert_close(output.mean((-2, -1)), x.mean((-2, -1)).double(), atol=1e-12, rtol=0)
    (output.square().mean() + difference).backward()
    assert torch.isfinite(x.grad).all()
    assert model.context_builder[0].weight.grad.abs().sum() > 0
    assert model.context_mean[0].weight.grad.abs().sum() > 0
    assert model.finalizer[-1].weight.grad.abs().sum() > 0


def test_identity_network_has_zero_difference_despite_changed_output_scale(monkeypatch):
    model = PatchConverter(2.0, 5.0).double()
    monkeypatch.setattr(model, "network_output", lambda normalized, mean: normalized)
    x = torch.randn(3, 1, 10, 10, dtype=torch.float64) + 4
    original = x.clone()
    mean = x.mean((-2, -1), keepdim=True)
    output, difference = model(x)
    torch.testing.assert_close(difference, torch.zeros((), dtype=torch.float64))
    torch.testing.assert_close(output, mean + (x - mean) * 2 / 5)
    torch.testing.assert_close(model.eval()(x), output)
    torch.testing.assert_close(x, original)


def test_difference_compares_signed_direct_network_output_before_sinh():
    model = PatchConverter(3.0, 5.0).double()
    with torch.no_grad():
        model.finalizer[-1].weight.zero_()
        model.finalizer[-1].bias.fill_(-0.7)
    x = torch.randn(2, 1, 10, 10, dtype=torch.float64)
    output, difference = model(x)
    u = torch.asinh((x - x.mean((-2, -1), keepdim=True)) * 3)
    torch.testing.assert_close(difference, (-0.7 - u).square().mean())
    torch.testing.assert_close(output, x.mean((-2, -1), keepdim=True).expand_as(x))


def test_dct_loss_means_logs_before_averaging_and_ignores_dc():
    basis = dct_basis()
    logs = np.linspace(-3, 1, 100).reshape(10, 10)
    coefficients = np.stack((np.exp(logs - 1), np.exp(logs + 1)))
    coefficients[:, 0, 0] = (10, -20)
    patches = torch.tensor((basis.T @ coefficients @ basis)[:, None], dtype=torch.float64, requires_grad=True)
    epsilon = np.full(99, 0.01)
    expected = np.log(np.hypot(coefficients.reshape(2, 100)[:, 1:], epsilon)).mean(axis=0)
    criterion = DCTMeanLoss(expected, epsilon)
    loss, actual = criterion(patches)
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-12)
    assert loss.item() < 1e-20
    torch.testing.assert_close(criterion.log_means(patches + 100), actual, atol=1e-10, rtol=1e-10)
    shifted = DCTMeanLoss(expected + 0.5, epsilon)
    positive_loss, _ = shifted(patches)
    assert positive_loss.item() > 0.2
    positive_loss.backward()
    assert torch.isfinite(patches.grad).all() and patches.grad.abs().sum() > 0


def test_reconstruction_preserves_small_decoded_variations_before_dct(monkeypatch):
    model = PatchConverter(1, 1e8)
    raw = torch.linspace(-1, 1, 100).reshape(1, 1, 10, 10)
    monkeypatch.setattr(model, "network_output", lambda normalized, mean: raw)
    output, _ = model(torch.ones(1, 1, 10, 10))
    assert output.dtype == torch.float64
    assert model.context_builder[0].weight.dtype == torch.float32
    assert output.std(correction=0) > 1e-9
    assert output.float().std(correction=0) == 0
    torch.testing.assert_close(output.mean(), torch.tensor(1., dtype=torch.float64), atol=1e-15, rtol=0)


@pytest.mark.parametrize("s", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_asinh_scale_is_rejected(s):
    with pytest.raises(ValueError, match="finite and positive"):
        PatchConverter(1.0, s)
