import unittest

import pytest
import torch
from torch.nn.utils import parametrize

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.models import deep_conv2d, deep_linear, parse_conv2d_layer_spec
from terrain_higan.models.patch_critic import CriticPatchFeatures, PatchCritic


def test_default_model_builders_preserve_negative_features_and_gradients():
    for network, shape in ((deep_linear([2, 2, 1]), (1, 2)),
                           (deep_conv2d(1, "c2/k1 c1/k1"), (1, 1, 2, 2))):
        with torch.no_grad():
            for layer in network:
                if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                    layer.weight.fill_(1.)
                    layer.bias.zero_()
        values = torch.full(shape, -1., requires_grad=True)
        output = network(values)
        assert (output < 0).all()
        output.sum().backward()
        assert (values.grad > 0).all()


def test_upscaler_training_and_inference_use_leaky_hidden_activations():
    from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
    from terrain_higan.inference.models import Upscaler
    from terrain_higan.projects.zn_map_upscaler.save import upscaler_layers

    training = ZnUpscalerModel("c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
    for model in (training, Upscaler(layers=upscaler_layers(training)), PatchCritic("c8/k3 c4/k1")):
        assert any(isinstance(layer, torch.nn.LeakyReLU) for layer in model.modules())
        assert not any(isinstance(layer, torch.nn.ReLU) for layer in model.modules())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_critic_features_keep_shape_and_zero_missing_neighbors(device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    differences = CriticPatchFeatures(2.0).to(device)
    patch = torch.tensor([[2., 4., 8.], [12., 22., 40.]], device=device).reshape(1, 1, 2, 3)
    patch.requires_grad_()
    features = differences(patch)
    expected_differences = patch.new_tensor((
        ((0, 0, 0), (-10, -18, -32)),
        ((2, 4, 0), (10, 18, 0)),
        ((10, 18, 32), (0, 0, 0)),
        ((0, -2, -4), (0, -10, -18)),
    ))
    assert features.shape == (1, 5, 2, 3)
    torch.testing.assert_close(features[:, :1], patch)
    torch.testing.assert_close(features[0, 1:], (expected_differences / 2).asinh())
    torch.testing.assert_close(differences(torch.full_like(patch, 11.))[:, 1:], torch.zeros_like(features[:, 1:]))
    features[:, 1:].square().sum().backward()
    assert patch.grad.isfinite().all() and patch.grad.abs().sum() > 0


class DeepConv2dTest(unittest.TestCase):
    def test_shared_parser_requires_prefixed_fields(self) -> None:
        for spec in ("c8/k3", "k3/c8"):
            self.assertEqual(parse_conv2d_layer_spec(spec), (8, 3, 1, 1))
        for spec in ("c4/k3/s2",):
            self.assertEqual(parse_conv2d_layer_spec(spec), (4, 3, 2, 1))
        for spec in ("c4/k3/d2",):
            self.assertEqual(parse_conv2d_layer_spec(spec), (4, 3, 1, 2))
        self.assertEqual(parse_conv2d_layer_spec("c128/s1/d1/k1"), (128, 1, 1, 1))
        for spec in ("8/3", "4/3/2", "4/3/1/2", "8", "8/3/2/1/1", "0/3", "8/0", "8/3/0", "c4/k3/s0",
                     "c4/k3/d0", "c4/c8/k3", "c4/k3/p1", "c4/s1"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_conv2d_layer_spec(spec)

    def test_explicit_layer_dilation_overrides_only_that_layers_default(self) -> None:
        network = deep_conv2d(1, "c4/k3 c2/k3/d1", dilation=2)
        convolutions = [layer for layer in network if isinstance(layer, torch.nn.Conv2d)]
        self.assertEqual([layer.dilation for layer in convolutions], [(2, 2), (1, 1)])
        self.assertEqual(tuple(network(torch.randn(2, 1, 9, 9)).shape), (2, 2, 3, 3))

    def test_stride_and_dilation_fields_control_the_convolution(self) -> None:
        network = deep_conv2d(2, "c8/k3/s2/d2 c4/k1")
        inputs = torch.randn(3, 2, 13, 15, requires_grad=True)
        self.assertEqual(tuple(network(inputs).shape), (3, 4, 5, 6))
        self.assertEqual(network[0].stride, (2, 2))
        self.assertEqual(network[0].dilation, (2, 2))
        network(inputs).sum().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_explicit_layer_stride_overrides_common_stride_only_when_specified(self) -> None:
        network = deep_conv2d(1, "c4/k3 c2/k1/s1", stride=2)
        self.assertEqual(network[0].stride, (2, 2))
        self.assertEqual(network[2].stride, (1, 1))

    def test_per_layer_dilations_preserve_dense_receptive_fields(self) -> None:
        network = deep_conv2d(1, "c2/k3 c2/k3/d2 c2/k3/d2 c2/k3/d2 c1/k3")
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.fill_(1.0)
        patches = torch.ones(1, 1, 17, 17, requires_grad=True)
        features = patches
        receptive_field = 1
        for layer in network:
            features = layer(features)
            if not isinstance(layer, torch.nn.Conv2d):
                continue
            receptive_field += (layer.kernel_size[0] - 1) * layer.dilation[0]
            self.assertEqual(features.shape[-2:], (18 - receptive_field,) * 2)
            gradient = torch.autograd.grad(features[0, 0, 0, 0], patches, retain_graph=True)[0]
            expected_support = torch.zeros_like(patches, dtype=torch.bool)
            expected_support[..., :receptive_field, :receptive_field] = True
            self.assertTrue(torch.equal(gradient != 0, expected_support))
        self.assertEqual(receptive_field, 17)

    def test_invalid_convolution_or_shuffle_specs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate Conv2d field"):
            deep_conv2d(1, "2/3/1/1/1")
        with self.assertRaisesRegex(ValueError, "Invalid shuffle spec"):
            deep_conv2d(4, "shuffle/2/2")
        with self.assertRaisesRegex(ValueError, "divisible by 4"):
            deep_conv2d(6, "shuffle/2")

    def test_shuffle_spec_tracks_channels_shapes_and_gradients(self) -> None:
        network = deep_conv2d(9, "c4/k3 c4/k3/d2 shuffle/2 c2/k3 c2/k3")
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.fill_(0.01)
        inputs = torch.ones(2, 9, 15, 17, requires_grad=True)
        output = network(inputs)
        self.assertIsInstance(network[4], torch.nn.PixelShuffle)
        self.assertEqual(network[5].in_channels, 1)
        self.assertEqual(output.shape, (2, 2, 14, 18))
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertGreater(inputs.grad.abs().sum().item(), 0)
        for parameter in network.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_spectral_normalization_preserves_conv_options_and_gradients(self) -> None:
        for spectral_norm in (False, True):
            with self.subTest(spectral_norm=spectral_norm):
                network = deep_conv2d(
                    2, "c4/k3 c3/k1", activation=torch.nn.SiLU,
                    spectral_norm=spectral_norm, bias=False, stride=2,
                )
                patches = torch.randn(2, 2, 9, 9, requires_grad=True)
                output = network(patches)
                self.assertEqual(output.shape, (2, 3, 2, 2))
                output.square().mean().backward()
                self.assertTrue(torch.isfinite(patches.grad).all())
                self.assertGreater(patches.grad.abs().sum().item(), 0)
                for layer in network:
                    if isinstance(layer, torch.nn.Conv2d):
                        self.assertIsNone(layer.bias)
                        self.assertEqual(parametrize.is_parametrized(layer, "weight"), spectral_norm)
                for parameter in network.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_default_keeps_plain_weights_and_normalization_removes_weight_scale(self) -> None:
        plain = deep_conv2d(1, "c4/k3 c2/k1")
        explicit_plain = deep_conv2d(1, "c4/k3 c2/k1", spectral_norm=False)
        explicit_plain.load_state_dict(plain.state_dict())
        patches = torch.randn(2, 1, 5, 5)
        torch.testing.assert_close(plain(patches), explicit_plain(patches), rtol=0, atol=0)
        for layer in plain:
            self.assertFalse(parametrize.is_parametrized(layer, "weight"))

        normalized = deep_conv2d(1, "c4/k3 c2/k1", spectral_norm=True).eval()
        expected = normalized(patches).detach()
        with torch.no_grad():
            for layer in normalized:
                if isinstance(layer, torch.nn.Conv2d):
                    layer.parametrizations.weight.original.mul_(3.0)
        torch.testing.assert_close(normalized(patches), expected)
