"""Verify the critic keeps spatial patches and elevation conditioning separate.

The supported patch sizes must preserve every spatial score without a flattened
linear patch path. The critic receives standardized terrain and its statistics.
"""
import unittest

import torch
from torch import nn
from torch.nn.utils.parametrize import is_parametrized

from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic, normalize_patch


class PatchCriticTest(unittest.TestCase):
    def test_all_levels_preserve_all_configured_scores(self):
        for z_level, size in enumerate(PATCH_SIZES[:11]):
            with self.subTest(z_level=z_level):
                critic = PatchCritic(PatchGeneratorConfig(z_level=z_level).critic_layer_specs)
                inputs = torch.randn(3, 1, size, size, requires_grad=True)
                score_maps = []
                handle = critic.network.register_forward_hook(lambda module, args, result: score_maps.append(result))
                output = critic(*normalize_patch(inputs))
                handle.remove()
                self.assertEqual(tuple(output.shape), (3, score_maps[0][0].numel()))
                self.assertIsInstance(critic.first_layer, ContextAwareConv2d)
                self.assertTrue(all(isinstance(layer, (nn.Conv2d, nn.LeakyReLU)) for layer in critic.network))
                # Context and spatial features are mixed by a pointwise conv;
                # no flattened linear patch path is introduced.
                linears = [module for module in critic.modules() if isinstance(module, nn.Linear)]
                self.assertEqual(linears, [])
                self.assertEqual(critic.first_layer.linear.kernel_size, (1, 1))
                self.assertEqual(critic.first_layer.linear.in_channels, critic.first_layer.conv.out_channels + 2)
                for layer in critic.modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        self.assertFalse(is_parametrized(layer, "weight"))
                self.assertFalse(list(critic.named_buffers()))
                convolutions = [critic.first_layer.conv, critic.first_layer.linear,
                                *(layer for layer in critic.network if isinstance(layer, nn.Conv2d))]
                for layer in convolutions:
                    self.assertIn(layer.kernel_size, ((1, 1), (2, 2), (3, 3)))
                    self.assertEqual(layer.padding, (0, 0))
                    self.assertLessEqual(layer.in_channels, 4 * layer.out_channels)
                self.assertEqual(convolutions[-1].kernel_size, (1, 1))
                output.square().mean().backward()
                self.assertTrue(torch.isfinite(inputs.grad).all())
                self.assertGreater(inputs.grad.abs().sum().item(), 0)
                self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in critic.parameters()))

    def test_critic_uses_patch_mean_and_log_std_as_context(self):
        torch.manual_seed(5)
        critic = PatchCritic("c8/k3 c4/k2 c4/k1").eval()
        base = torch.randn(1, 1, 4, 4)
        inputs = torch.cat((base, base + 2, base * 0.01)).requires_grad_()
        arguments = []
        handle = critic.first_layer.register_forward_pre_hook(lambda module, args: arguments.append(args))
        scores = critic(*normalize_patch(inputs))
        handle.remove()
        standardized, context = arguments[0]
        torch.testing.assert_close(standardized, standardized[:1].expand_as(standardized))
        mean = inputs.mean((2, 3))
        std = inputs.std((2, 3), correction=0)
        torch.testing.assert_close(
            standardized, torch.asinh(2 * (inputs - mean[:, :, None, None]) / std[:, :, None, None]),
        )
        torch.testing.assert_close(context, torch.cat((mean, std.log()), dim=1))
        self.assertFalse(torch.equal(scores[0], scores[1]))
        self.assertFalse(torch.equal(scores[0], scores[2]))
        scores.sum().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertGreater(inputs.grad.abs().sum().item(), 0)

    def test_flat_patch_scores_and_gradients_are_finite(self):
        critic = PatchCritic("c8/k3 c4/k1")
        inputs = torch.full((2, 1, 3, 3), 0.25, requires_grad=True)
        asinh_patch, mean, log_std = normalize_patch(inputs)
        torch.testing.assert_close(asinh_patch, torch.zeros_like(asinh_patch))
        scores = critic(asinh_patch, mean, log_std)
        self.assertTrue(torch.isfinite(scores).all())
        scores.sum().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_explicit_layer_specs(self):
        for level, specs in ((0, "c8/k3 c4/k1"), (10, "c8/k3 c8/k3 c4/k3 c4/k3 c4/k2 c4/k1")):
            config = PatchGeneratorConfig(z_level=level, critic_layer_specs=specs)
            critic = PatchCritic(config.critic_layer_specs)
            patches = torch.randn(1, 1, config.patch_size, config.patch_size)
            self.assertEqual(tuple(critic(*normalize_patch(patches)).shape), (1, 4))

    def test_dilated_spatial_scores_are_all_returned_and_receive_gradients(self):
        specs = "c8/k3 c4/k2/d2 c1/k1"
        PatchGeneratorConfig(z_level=5, critic_layer_specs=specs)  # 8x8 -> 4x4 scores.
        critic = PatchCritic(specs)
        scores = critic(*normalize_patch(torch.randn(2, 1, 8, 8)))
        self.assertEqual(tuple(scores.shape), (2, 16))
        scores.sum().backward()
        torch.testing.assert_close(critic.network[-1].bias.grad, torch.tensor([32.]))

    def test_no_score_channel_is_discarded(self):
        critic = PatchCritic("c8/k3 c4/k1")
        scores = critic(*normalize_patch(torch.randn(2, 1, 3, 3)))
        scores.sum().backward()
        torch.testing.assert_close(critic.network[-1].bias.grad, torch.full((4,), 2.))

    def test_first_context_layer_honors_its_configured_dilation(self):
        specs = "c8/k3/d2 c4/k1"
        PatchGeneratorConfig(z_level=3, critic_layer_specs=specs)  # 6x6 -> 2x2 scores.
        critic = PatchCritic(specs)
        self.assertEqual(critic.first_layer.conv.dilation, (2, 2))
        self.assertEqual(tuple(critic(*normalize_patch(torch.randn(2, 1, 6, 6))).shape), (2, 16))

    def test_invalid_kernels_channel_reductions_and_spatial_coverage_are_rejected(self):
        for specs in ("c8/k4 c4/k1", "c32/k3 c4/k1", "c8/k3 c4/k2", "c8/k3/d2 c4/k1", ""):
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                PatchGeneratorConfig(z_level=0, critic_layer_specs=specs)
        with self.assertRaises(ValueError):
            PatchGeneratorConfig(z_level=0, critic_layer_specs="c8/k3 c4/k2/d2 c1/k1")

    def test_strided_context_and_tail_use_the_configured_stride(self):
        specs = "c8/k3/s2 c4/k2/s2 c1/k1"
        PatchGeneratorConfig(z_level=7, critic_layer_specs=specs)  # 10 -> 4 -> 2.
        critic = PatchCritic(specs)
        self.assertEqual(critic.first_layer.conv.stride, (2, 2))
        self.assertEqual(tuple(critic(*normalize_patch(torch.randn(2, 1, 10, 10))).shape), (2, 4))
