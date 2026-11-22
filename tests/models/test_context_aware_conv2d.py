"""Shared pointwise feature/context mixing and convolution geometry."""
import pytest
import torch

from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d


def test_context_mixing_is_full_linear_map_and_relu_with_context_gradients():
    layer = ContextAwareConv2d(2, 4, 3, 3).double()
    with torch.no_grad():
        layer.linear.bias.fill_(2)
    x = torch.randn(2, 2, 7, 7, dtype=torch.float64, requires_grad=True)
    context = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    features = layer.conv(x)
    joined = torch.cat((features, context[:, :, None, None].expand(-1, -1, 5, 5)), dim=1)
    expected = torch.nn.functional.linear(joined.permute(0, 2, 3, 1),
                                           layer.linear.weight[:, :, 0, 0], layer.linear.bias).relu()
    actual = layer(x, context)
    torch.testing.assert_close(actual, expected.permute(0, 3, 1, 2))
    actual.sum().backward()
    assert context.grad.abs().sum() > 0
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("stride,dilation,groups", [(1, 1, 1), (2, 1, 2), (1, 2, 2)])
def test_context_broadcast_preserves_spatial_conv_options(stride, dilation, groups):
    layer = ContextAwareConv2d(4, 8, 3, 3, stride=stride, dilation=dilation, groups=groups)
    x = torch.randn(2, 4, 11, 13)
    context = torch.randn(2, 3)
    actual = layer(x, context)
    spatial = layer.conv(x)
    expected = torch.relu(layer.linear(torch.cat(
        (spatial, context[:, :, None, None].expand(-1, -1, *spatial.shape[-2:])), dim=1)))
    torch.testing.assert_close(actual, expected)
    assert actual.shape == spatial.shape
    assert layer.linear.groups == 1
    assert (actual >= 0).all()


def test_leaky_activation_preserves_negative_context_and_its_gradient():
    layer = ContextAwareConv2d(1, 1, 1, 1, activation=torch.nn.LeakyReLU)
    with torch.no_grad():
        layer.conv.weight.zero_()
        layer.conv.bias.zero_()
        layer.linear.weight.zero_()
        layer.linear.weight[0, 1, 0, 0] = 1
        layer.linear.bias.zero_()
    context = torch.tensor([[-2.]], requires_grad=True)
    output = layer(torch.zeros(1, 1, 1, 1), context)
    torch.testing.assert_close(output, torch.full_like(output, -0.02))
    output.sum().backward()
    torch.testing.assert_close(context.grad, torch.full_like(context, 0.01))
