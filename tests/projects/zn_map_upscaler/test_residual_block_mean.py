import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.models.upscaling import upscale_input_map_2x
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.stages import (
    ZnUpscalerStepData,
    ZnUpscalerTensorBoardStage,
    parent_mean_loss,
)
from terrain_higan.training import TrainingContext


class ParentMeanTest(unittest.TestCase):
    def test_parent_mean_covers_every_block_and_only_updates_children(self) -> None:
        parents = torch.arange(30.0).reshape(1, 1, 5, 6).expand(4, -1, -1, -1).requires_grad_()
        detail = torch.tensor([[[[0.75, -0.25], [-0.25, -0.25]]]]).repeat(4, 1, 5, 6)
        output = F.interpolate(parents.detach(), scale_factor=2, mode="nearest") + detail
        self.assertEqual(parent_mean_loss(output, parents).item(), 0.)
        biases = torch.ones_like(parents)
        biases[1::2].neg_()
        output = (output + F.interpolate(biases, scale_factor=2, mode="nearest")).requires_grad_()
        self.assertEqual(biases.mean().item(), 0.)
        loss = parent_mean_loss(output, parents)
        torch.testing.assert_close(loss, torch.tensor(1.))
        loss.backward()
        expected_gradient = F.interpolate(biases, scale_factor=2, mode="nearest") * (2 / output.numel())
        torch.testing.assert_close(output.grad, expected_gradient)
        self.assertIsNone(parents.grad)

    def test_rectangular_output_alignment_and_meter_diagnostics(self) -> None:
        model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "clipper" not in name:
                    parameter.zero_()
            model._network[-1].bias.fill_(1.0)
        input_map = torch.linspace(0.0, 0.02, 12 * 15).reshape(1, 1, 12, 15)
        input_map[..., 4, 4] = 2 * TERRAIN_STATS[20].dataset_maximum_value
        _, residuals, output_map = model(input_map, torch.zeros(1, 4, 12, 15)).split(1, dim=1)
        parent_map = input_map[..., 4:-4, 4:-4]
        learned_residual = model.output_response(torch.tensor(1.0))
        expected_parent = upscale_input_map_2x(input_map)[..., 8:-8, 8:-8]
        reference_parent = expected_parent
        expected_residuals = learned_residual + (expected_parent - reference_parent)
        torch.testing.assert_close(residuals, expected_residuals, rtol=0, atol=0)
        expected_output = reference_parent + expected_residuals
        expected_drift = F.avg_pool2d(expected_output, 2, 2) - parent_map
        torch.testing.assert_close(F.avg_pool2d(output_map, 2, 2) - parent_map, expected_drift, atol=1e-8, rtol=1e-4)
        torch.testing.assert_close(
            parent_mean_loss(output_map, parent_map),
            expected_drift.square().mean(),
        )

        data = ZnUpscalerStepData()
        data.input_map = input_map
        data.input_metric_patches = parent_map
        data.denormalized_residuals = residuals.detach()
        data.output_map = output_map.detach()
        for name in (
                "generator_loss", "generator_adversarial_loss", "generator_hyperplane_loss",
                "log_pixel_step", "log_pixel_step_loss",
                "raw_output", "real_normalized", "real_normalization_loss", "critic_loss",
                "generator_parent_mean_loss", "raw_moments_loss",
                "critic_adversarial_loss", "critic_center_loss", "critic_l1_loss",
        ):
            setattr(data, name, torch.tensor(0.0))
        writer = Mock()
        logger = ZnUpscalerTensorBoardStage(writer, log_every_steps=1, image_every_steps=100)
        logger._log_scalars(data, 1)
        values = {call.args[0]: call.args[1] for call in writer.add_scalar.call_args_list}
        expected_block_means_meters = F.avg_pool2d(expected_residuals, 2, 2) * TERRAIN_STATS[0].elevation_std_m
        self.assertEqual(values["residuals/block_mean_meters_mean"], expected_block_means_meters.mean().item())
        self.assertEqual(values["residuals/block_mean_meters_rms"], expected_block_means_meters.square().mean().sqrt().item())
        drift_meters = (F.avg_pool2d(data.output_map, 2, 2) - parent_map) * TERRAIN_STATS[0].elevation_std_m
        self.assertEqual(values["consistency/output_parent_drift_meters_mean"], drift_meters.mean().item())
        self.assertEqual(values["consistency/output_parent_drift_meters_rms"], drift_meters.square().mean().sqrt().item())
        self.assertAlmostEqual(values["consistency/output_parent_drift_meters_mean"],
                               values["residuals/block_mean_meters_mean"], places=3)
