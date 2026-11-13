import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.models.upscaling import upscale_input_map_2x
from terrain_higan.etopo.normalization import (
    denormalize_residuals,
    level_elevation_clip_range,
    normalize_residuals,
)
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.stages import (
    ZnUpscalerStepData,
    ZnUpscalerTensorBoardStage,
    residual_map_mean_loss,
    parent_mean_loss,
)
from terrain_higan.training import TrainingContext


class ResidualMapMeanTest(unittest.TestCase):
    def test_parent_mean_loss_and_prediction_gradients_are_zoom_relative(self) -> None:
        reference_loss, reference_gradient = None, None
        for divisor in (0.1, 0.01, 0.001):
            prediction = torch.ones(1, 1, 4, 4, requires_grad=True)
            output = prediction * divisor
            loss = parent_mean_loss(output, torch.zeros(1, 1, 2, 2),
                                    rows=torch.tensor([0]), columns=torch.tensor([0]),
                                    patch_size=4, residual_divisor=divisor)
            gradient, = torch.autograd.grad(loss, prediction)
            if reference_loss is None:
                reference_loss, reference_gradient = loss, gradient
            torch.testing.assert_close(loss, reference_loss)
            torch.testing.assert_close(gradient, reference_gradient)

    def test_parent_mean_alignment_detail_local_biases_and_gradients(self) -> None:
        parents = torch.arange(30.0).reshape(1, 1, 5, 6).expand(4, -1, -1, -1)
        input_map = F.pad(parents, (4, 4, 4, 4), value=999.).requires_grad_()
        detail = torch.tensor([[[[0.75, -0.25], [-0.25, -0.25]]]]).repeat(4, 1, 5, 6)
        output = F.interpolate(parents, scale_factor=2, mode="nearest") + detail
        rows, columns = torch.tensor([2, 3, 2, 3]), torch.tensor([2, 2, 3, 3])
        kwargs = dict(rows=rows, columns=columns, patch_size=4, residual_divisor=1.)
        self.assertEqual(parent_mean_loss(output, input_map, **kwargs).item(), 0.)
        biases = torch.ones_like(parents)
        biases[1::2].neg_()
        output = (output + F.interpolate(biases, scale_factor=2, mode="nearest")).requires_grad_()
        self.assertEqual(biases.mean().item(), 0.)
        loss = parent_mean_loss(output, input_map, **kwargs)
        torch.testing.assert_close(loss, torch.tensor(1.))
        loss.backward()
        expected_gradient = torch.zeros_like(output)
        # Nine complete parent blocks across the four possible start phases.
        for index, (row, column) in enumerate(zip(rows.tolist(), columns.tolist())):
            first_row, first_column = 2 * ((row + 1) // 2), 2 * ((column + 1) // 2)
            last_row, last_column = 2 * ((row + 4) // 2), 2 * ((column + 4) // 2)
            expected_gradient[index, :, first_row:last_row, first_column:last_column] = (-1 if index % 2 else 1) / 18
        torch.testing.assert_close(output.grad, expected_gradient)
        self.assertIsNone(input_map.grad)

    def test_zero_sum_detail_and_opposing_local_biases(self) -> None:
        detail = torch.tensor([[[[3.0, -1.0], [-1.0, -1.0]]]])
        self.assertEqual(residual_map_mean_loss(detail, 0.5).item(), 0.0)
        biased = torch.cat((detail + 1.0, detail - 1.0), dim=-1)
        self.assertEqual(biased.mean().item(), 0.0)
        self.assertEqual(residual_map_mean_loss(biased, 0.5).item(), 0.0)
        repeated = biased.repeat(3, 1, 2, 4)
        torch.testing.assert_close(residual_map_mean_loss(repeated, 0.5), torch.tensor(0.0))

    def test_opposing_patch_biases_do_not_cancel_across_batch(self) -> None:
        residuals = torch.stack((torch.ones(1, 4, 6), -torch.ones(1, 4, 6)))
        residuals.requires_grad_()
        loss = residual_map_mean_loss(residuals, 0.5)
        self.assertEqual(loss.item(), 4.0)
        gradient, = torch.autograd.grad(loss, residuals)
        torch.testing.assert_close(gradient[0], torch.full((1, 4, 6), 1 / 6))
        torch.testing.assert_close(gradient[1], torch.full((1, 4, 6), -1 / 6))
        repeated = residuals.detach().repeat(3, 1, 2, 4)
        self.assertEqual(residual_map_mean_loss(repeated, 0.5).item(), 4.0)

    def test_loss_uses_linear_residuals_after_inverse_sinh(self) -> None:
        transformed = torch.tensor([[[[2.0, -1.0], [-1.0, 0.0]]]])
        self.assertEqual(transformed.sum().item(), 0.0)
        divisor = TERRAIN_STATS[5].residual_divisor
        residuals = denormalize_residuals(transformed, 5)
        self.assertGreater(residual_map_mean_loss(residuals, divisor).item(), 0.0)
        linear = torch.tensor([[[[3.0, -1.0], [-1.0, -1.0]]]]) * divisor
        self.assertNotEqual(normalize_residuals(linear, 5).sum().item(), 0.0)
        torch.testing.assert_close(residual_map_mean_loss(linear, divisor), torch.tensor(0.0), atol=1e-12, rtol=0)

    def test_zoom_scaling_and_gradients_through_sinh(self) -> None:
        reference = torch.tensor([[[[2.0, -1.0], [-1.0, 0.0]]]])
        losses, gradients = [], []
        for z_level in (5, 10, 20):
            transformed = reference.clone().requires_grad_()
            residuals = denormalize_residuals(transformed, z_level)
            loss = residual_map_mean_loss(residuals, TERRAIN_STATS[z_level].residual_divisor)
            gradient, = torch.autograd.grad(loss, transformed)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue((gradient != 0).all())
            expected_gradient = reference.sinh().mean() * reference.cosh() / 2
            torch.testing.assert_close(gradient, expected_gradient)
            losses.append(loss)
            gradients.append(gradient)
        for loss, gradient in zip(losses[1:], gradients[1:]):
            torch.testing.assert_close(loss, losses[0])
            torch.testing.assert_close(gradient, gradients[0])

    def test_rectangular_output_alignment_and_meter_diagnostics(self) -> None:
        model = ZnUpscalerModel(z_level=20, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "clipper" not in name:
                    parameter.zero_()
            model._network[-1].bias.fill_(1.0)
        input_map = torch.linspace(0.0, 0.02, 12 * 15).reshape(1, 1, 12, 15)
        input_map[..., 4, 4] = 2 * TERRAIN_STATS[20].dataset_maximum_value
        residuals, output_map = model(input_map, torch.zeros(1, 4, 12, 15)).split(1, dim=1)
        parent_map = input_map[..., 4:-4, 4:-4]
        learned_residual = denormalize_residuals(torch.tensor(1.0), 20)
        expected_parent = upscale_input_map_2x(input_map)[..., 8:-8, 8:-8]
        reference_parent = expected_parent
        expected_residuals = learned_residual + (expected_parent - reference_parent)
        torch.testing.assert_close(residuals, expected_residuals, rtol=0, atol=0)
        expected_output = model.global_clipper(reference_parent + expected_residuals)
        expected_drift = F.avg_pool2d(expected_output, 2, 2) - parent_map
        torch.testing.assert_close(F.avg_pool2d(output_map, 2, 2) - parent_map, expected_drift, atol=1e-8, rtol=1e-4)
        torch.testing.assert_close(
            parent_mean_loss(output_map, input_map, rows=torch.tensor([0]), columns=torch.tensor([0]), patch_size=4,
                             residual_divisor=TERRAIN_STATS[20].residual_divisor),
            (expected_drift[..., :2, :2] / TERRAIN_STATS[20].residual_divisor).square().mean(),
        )

        data = ZnUpscalerStepData()
        data.input_map = input_map
        data.input_metric_patches = parent_map
        data.denormalized_residuals = residuals.detach()
        data.output_map = output_map.detach()
        for name in (
                "generator_loss", "generator_adversarial_loss", "generator_hyperplane_loss",
                "generator_residual_bounds_loss", "generator_residual_map_mean_loss",
                "generator_residual_map_mean_loss_weighted", "critic_loss",
                "generator_parent_mean_loss",
                "critic_adversarial_loss", "critic_center_loss", "critic_l1_loss",
        ):
            setattr(data, name, torch.tensor(0.0))
        writer = Mock()
        logger = ZnUpscalerTensorBoardStage(writer, z_level=20, log_every_steps=1, image_every_steps=100)
        logger._log_scalars(data, 1)
        values = {call.args[0]: call.args[1] for call in writer.add_scalar.call_args_list}
        expected_block_means_meters = F.avg_pool2d(expected_residuals, 2, 2) * TERRAIN_STATS[0].elevation_std_m
        self.assertEqual(values["residuals/block_mean_meters_mean"], expected_block_means_meters.mean().item())
        self.assertEqual(values["residuals/block_mean_meters_rms"], expected_block_means_meters.square().mean().sqrt().item())
        drift_meters = (F.avg_pool2d(data.output_map, 2, 2) - parent_map) * TERRAIN_STATS[0].elevation_std_m
        self.assertEqual(values["consistency/output_parent_drift_meters_mean"], drift_meters.mean().item())
        self.assertEqual(values["consistency/output_parent_drift_meters_rms"], drift_meters.square().mean().sqrt().item())
        self.assertLess(values["consistency/output_parent_drift_meters_mean"], values["residuals/block_mean_meters_mean"])
