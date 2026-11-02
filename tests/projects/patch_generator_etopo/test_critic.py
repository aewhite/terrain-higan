"""Verify the critic keeps spatial patches and elevation conditioning separate.

All z0-z20 patch sizes must preserve every spatial score without a flattened
linear patch path. Feature weights use spectral normalization, the score head
does not, and both inputs must influence training gradients.
"""
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.utils.parametrize import is_parametrized

from terrain_higan.models.context_aware_conv2d import ContextAwareConv2d
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic


class PatchCriticTest(unittest.TestCase):
    def test_all_levels_preserve_all_configured_scores(self):
        for z_level, size in enumerate(PATCH_SIZES):
            with self.subTest(z_level=z_level):
                critic = PatchCritic(PatchGeneratorConfig(z_level=z_level).critic_layer_specs)
                inputs = torch.randn(3, 1, size, size, requires_grad=True)
                targets = torch.tensor([[-1.], [0.], [1.]])
                score_maps = []
                handle = critic.network.register_forward_hook(lambda module, args, result: score_maps.append(result))
                output = critic(inputs, targets)
                handle.remove()
                self.assertEqual(tuple(output.shape), (3, score_maps[0][0].numel()))
                self.assertIsInstance(critic.first_layer, ContextAwareConv2d)
                self.assertTrue(all(isinstance(layer, (nn.Conv2d, nn.LeakyReLU)) for layer in critic.network))
                # The required context-aware layer uses one linear projection
                # for elevation modulation; patch features never use it.
                linears = [module for module in critic.modules() if isinstance(module, nn.Linear)]
                self.assertEqual(linears, [critic.first_layer.linear])
                head = critic.network[-1]
                for layer in critic.modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        self.assertEqual(is_parametrized(layer, "weight"), layer is not head)
                convolutions = [critic.first_layer.conv, *(layer for layer in critic.network if isinstance(layer, nn.Conv2d))]
                for layer in convolutions:
                    self.assertIn(layer.kernel_size, ((1, 1), (2, 2), (3, 3)))
                    self.assertEqual(layer.padding, (0, 0))
                    self.assertLessEqual(layer.in_channels, 4 * layer.out_channels)
                self.assertEqual(convolutions[-1].kernel_size, (1, 1))
                output.square().mean().backward()
                self.assertTrue(torch.isfinite(inputs.grad).all())
                self.assertGreater(inputs.grad.abs().sum().item(), 0)
                self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in critic.parameters()))

    def test_context_is_passed_unchanged_and_controls_scores(self):
        critic = PatchCritic("8/3 4/2 4/1").eval()
        inputs = torch.randn(3, 1, 4, 4)
        targets = torch.tensor([[-1.], [0.], [1.]], requires_grad=True)
        # The project initializes context weights nonzero for spectral norm.
        # Eval mode freezes its power iteration during the score comparison.
        arguments = []
        handle = critic.first_layer.register_forward_pre_hook(lambda module, args: arguments.append(args))
        scores = critic(inputs, targets)
        handle.remove()
        self.assertIs(arguments[0][0], inputs)
        self.assertIs(arguments[0][1], targets)
        self.assertFalse(torch.equal(scores, critic(inputs, targets + 1)))
        scores.sum().backward()
        self.assertTrue(torch.isfinite(targets.grad).all())
        self.assertGreater(targets.grad.abs().sum().item(), 0)

    def test_explicit_layer_specs_and_cli_configuration(self):
        for size, specs in ((3, "8/3 4/1"), (10, "8/3 8/3 4/3 4/3 4/2 4/1")):
            critic = PatchCritic(specs)
            self.assertEqual(tuple(critic(torch.randn(1, 1, size, size), torch.zeros(1, 1)).shape), (1, 4))
        from terrain_higan.projects.patch_generator_etopo import train
        with patch.object(train, "train_patch_generator") as launch:
            train.main(["--critic-layer-specs", "12/3 4/1"])
            self.assertEqual(launch.call_args.args[0].critic_layer_specs, "12/3 4/1")
            train.main(["--z-level", "20"])
            config = launch.call_args.args[0]
            critic = PatchCritic(config.critic_layer_specs)
            inputs, targets = torch.randn(1, 1, 10, 10), torch.zeros(1, 1)
            expected_count = critic.network(critic.first_layer(inputs, targets))[0].numel()
            self.assertEqual(tuple(critic(inputs, targets).shape), (1, expected_count))

    def test_dilated_spatial_scores_are_all_returned_and_receive_gradients(self):
        specs = "8/3 c4/k2/d2 1/1"
        PatchGeneratorConfig(z_level=5, critic_layer_specs=specs)  # 8x8 -> 4x4 scores.
        critic = PatchCritic(specs)
        scores = critic(torch.randn(2, 1, 8, 8), torch.zeros(2, 1))
        self.assertEqual(tuple(scores.shape), (2, 16))
        scores.sum().backward()
        torch.testing.assert_close(critic.network[-1].bias.grad, torch.tensor([32.]))

    def test_no_score_channel_is_discarded(self):
        critic = PatchCritic("8/3 4/1")
        scores = critic(torch.randn(2, 1, 3, 3), torch.zeros(2, 1))
        scores.sum().backward()
        torch.testing.assert_close(critic.network[-1].bias.grad, torch.full((4,), 2.))

    def test_first_context_layer_honors_its_configured_dilation(self):
        specs = "c8/k3/d2 4/1"
        PatchGeneratorConfig(z_level=3, critic_layer_specs=specs)  # 6x6 -> 2x2 scores.
        critic = PatchCritic(specs)
        self.assertEqual(critic.first_layer.conv.dilation, (2, 2))
        self.assertEqual(tuple(critic(torch.randn(2, 1, 6, 6), torch.zeros(2, 1)).shape), (2, 16))

    def test_invalid_kernels_channel_reductions_and_spatial_coverage_are_rejected(self):
        for specs in ("8/4 4/1", "32/3 4/1", "8/3 4/2", "c8/k3/d2 4/1", ""):
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                PatchGeneratorConfig(z_level=0, critic_layer_specs=specs)
        with self.assertRaises(ValueError):
            PatchGeneratorConfig(z_level=0, critic_layer_specs="8/3 c4/k2/d2 1/1")

    def test_strided_context_and_tail_use_the_configured_stride(self):
        specs = "c8/k3/s2 c4/k2/s2 c1/k1"
        PatchGeneratorConfig(z_level=7, critic_layer_specs=specs)  # 10 -> 4 -> 2.
        critic = PatchCritic(specs)
        self.assertEqual(critic.first_layer.conv.stride, (2, 2))
        self.assertEqual(tuple(critic(torch.randn(2, 1, 10, 10), torch.zeros(2, 1)).shape), (2, 4))
