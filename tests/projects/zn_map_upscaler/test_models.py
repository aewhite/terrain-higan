import math
import unittest
import pytest

import torch
import torch.nn.functional as F

from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.etopo.normalization import level_elevation_clip_range
from terrain_higan.inference.models import Upscaler
from terrain_higan.models.upscaling import upscale_input_map_2x
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel, log_pixel_step_loss, upscaler_sin_cos_frequencies
from terrain_higan.projects.zn_map_upscaler.save import upscaler_layers


class ZnUpscalerModelTest(unittest.TestCase):
    def test_frequency_uses_a_quarter_cycle_per_typical_step(self) -> None:
        log_step = torch.tensor(math.log(0.125))
        low, high = upscaler_sin_cos_frequencies(log_step)
        torch.testing.assert_close(high * log_step.exp(), torch.tensor(0.25))
        torch.testing.assert_close(low * 8, high)
        _, high_after_doubling = upscaler_sin_cos_frequencies(log_step + math.log(2))
        torch.testing.assert_close(high_after_doubling, high / 2)

    def test_log_pixel_step_loss_pools_directions_and_ignores_flat_steps(self) -> None:
        parents = torch.tensor([[[[0., 1., 1.], [0., 4., 8.]]]], requires_grad=True)
        f = torch.tensor(0.0, requires_grad=True)
        target = math.log(1 * 4 * 4 * 3 * 7) / 5
        loss = log_pixel_step_loss(f, parents)
        torch.testing.assert_close(loss, torch.tensor(target**2))
        loss.backward()
        torch.testing.assert_close(f.grad, torch.tensor(-2 * target))
        self.assertIsNone(parents.grad)
        f.grad = None
        flat_loss = log_pixel_step_loss(f, torch.ones_like(parents))
        torch.testing.assert_close(flat_loss, torch.tensor(0.0))
        flat_loss.backward()
        torch.testing.assert_close(f.grad, torch.tensor(0.0))

    def test_learned_response_transforms_raw_output_and_retains_gradients(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        noise = torch.zeros(1, 4, 12, 15)
        for z_level in range(1, 21):
            for value in (-6.0, 6.0):
                with self.subTest(z_level=z_level, value=value):
                    model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                    with torch.no_grad():
                        for parameter in model._network.parameters():
                            parameter.zero_()
                        model._network[-1].bias.fill_(value)
                    raw, residuals, output = model(input_map, noise).split(1, dim=1)
                    expected = model.output_response(torch.tensor(value)).item()
                    torch.testing.assert_close(raw, torch.full_like(raw, value))
                    self.assertGreater(abs(expected), TERRAIN_STATS[z_level].dataset_maximum_raw_residual)
                    torch.testing.assert_close(residuals, torch.full_like(residuals, expected))
                    self.assertTrue(torch.isfinite(output).all())
                    residuals.square().mean().backward()
                    self.assertIsNone(model.log_pixel_step.grad)
                    self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model._network.parameters()))
                    self.assertGreater(value * model._network[-1].bias.grad.item(), 0)
                    inference = Upscaler(layers=upscaler_layers(model))
                    inference.load_state_dict(model.state_dict())
                    torch.testing.assert_close(
                        inference(input_map, noise), output,
                        rtol=0, atol=1e-6,
                    )

    def test_network_features_remain_coarse_until_the_middle_shuffle(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        input_map[..., 5, 6] = 0.01
        noise = torch.randn(1, 4, 12, 15) * 4
        expected_features = [input_map]
        high = torch.tensor(2.0)
        for frequency in (high / 8, high):
            phase = frequency * 2.0 * torch.pi * input_map
            expected_features.extend((phase.sin(), phase.cos()))
        expected_features.append(noise.clamp(-5, 5))
        expected_features = torch.cat(expected_features, dim=1)
        training = ZnUpscalerModel(
            layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1",
        )
        inference = Upscaler(layers=upscaler_layers(training))
        with torch.no_grad():
            training.log_pixel_step.fill_(math.log(0.125))
        inference.load_state_dict(training.state_dict())
        observed = []
        for model in (training, inference):
            model._network.register_forward_pre_hook(
                lambda module, inputs: observed.append(inputs[0].detach()),
            )
        _, _, training_output = training(input_map, noise).split(1, dim=1)
        inference_output = inference(input_map, noise)
        for features in observed:
            torch.testing.assert_close(features, expected_features, rtol=0, atol=0)
        torch.testing.assert_close(inference_output, training_output, rtol=0, atol=1e-6)

    def test_training_and_evaluation_outputs(self) -> None:
        model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
        input_map = torch.randn(2, 1, 12, 15) * 0.01
        noise = torch.randn(2, 4, 12, 15)
        training_maps = model(input_map, noise)
        self.assertEqual(training_maps.shape, (2, 3, 8, 14))
        _, residuals, output_map = training_maps.split(1, dim=1)
        self.assertEqual(residuals.shape, (2, 1, 8, 14))
        upscaled_input = upscale_input_map_2x(input_map)
        expected = (
                upscaled_input[..., 8:-8, 8:-8]
                + residuals
        )
        torch.testing.assert_close(output_map, expected, rtol=0, atol=0)
        model.eval()
        torch.testing.assert_close(model(input_map, noise), output_map, rtol=0, atol=0)
        self.assertEqual(model._network[0].in_channels, 9)
        self.assertIsInstance(model._network[-1], torch.nn.Conv2d)
        self.assertEqual(model._network[-1].out_channels, 1)

    def test_outputs_can_exceed_dataset_bounds_and_retain_gradients(self) -> None:
        for z_level in range(1, 21):
            lower, upper = level_elevation_clip_range(z_level)
            for bound, direction in ((lower, -1.0), (upper, 1.0)):
                with self.subTest(z_level=z_level, bound=bound):
                    model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                    with torch.no_grad():
                        for parameter in model._network.parameters():
                            parameter.zero_()
                        model._network[-1].bias.fill_(direction)
                    input_map = torch.full((1, 1, 12, 15), bound)
                    noise = torch.zeros(1, 4, 12, 15)
                    _, _, output = model(input_map, noise).split(1, dim=1)
                    self.assertTrue(torch.all(direction * (output - bound) > 0))
                    (direction * output.mean()).backward()
                    gradient = model._network[-1].bias.grad.item()
                    self.assertTrue(torch.isfinite(torch.tensor(gradient)))
                    self.assertGreater(direction * gradient, 0)
                    model.eval()
                    torch.testing.assert_close(model(input_map, noise), output, rtol=0, atol=0)
                    inference = Upscaler(layers=upscaler_layers(model))
                    inference.load_state_dict(model.state_dict())
                    torch.testing.assert_close(
                        inference(input_map, noise), output, rtol=0, atol=0,
                    )

    def test_zero_residual_preserves_nearest_parent_and_balance_gradient(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        input_map[..., 5, 6] = 0.001
        noise = torch.zeros(1, 4, 12, 15)
        baseline_parent = F.interpolate(input_map, scale_factor=2, mode="nearest")[..., 8:-8, 8:-8]
        model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
        with torch.no_grad():
            for parameter in model._network.parameters():
                parameter.zero_()
        network_outputs = []

        def capture_network_output(module, inputs, output):
            output.retain_grad()
            network_outputs.append(output)

        model._network.register_forward_hook(capture_network_output)
        _, residuals, output_map = model(input_map, noise).split(1, dim=1)
        expected_parent = baseline_parent
        expected_residual = torch.zeros_like(expected_parent)
        torch.testing.assert_close(residuals, expected_residual, rtol=0, atol=0)
        torch.testing.assert_close(output_map, expected_parent, rtol=0, atol=1e-10)
        torch.testing.assert_close(F.avg_pool2d(output_map, 2), input_map[..., 4:-4, 4:-4])
        block_means = F.avg_pool2d(residuals, 2, 2)
        torch.testing.assert_close(block_means, torch.zeros_like(block_means), rtol=0, atol=1e-10)
        with torch.no_grad():
            model._network[-1].bias.fill_(0.25)
        _, residuals, _ = model(input_map, noise).split(1, dim=1)
        loss = (F.avg_pool2d(residuals, 2, 2)).square().mean()
        loss.backward()
        self.assertGreater(loss.item(), 0.0)
        self.assertTrue(bool((network_outputs[-1].grad != 0).any()))

    @pytest.mark.export
    def test_dynamic_model_export(self) -> None:
        model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1").eval()
        with torch.no_grad():
            model._network[-1].bias.fill_(6.0)
        batch = torch.export.Dim("batch", min=1)
        height = torch.export.Dim("height", min=9)
        width = torch.export.Dim("width", min=9)
        spatial_dims = {0: batch, 2: height, 3: width}
        exported = torch.export.export(
            model,
            (torch.randn(2, 1, 32, 32), torch.randn(2, 4, 32, 32)),
            dynamic_shapes={"input_map": spatial_dims, "noise": spatial_dims},
        ).module()
        with torch.inference_mode():
            for batch_size, h, w in ((1, 13, 15), (3, 20, 18)):
                x = torch.randn(batch_size, 1, h, w)
                noise = torch.randn(batch_size, 4, h, w)
                output = exported(x, noise)
                torch.testing.assert_close(output, model(x, noise))
                self.assertTrue(torch.isfinite(output).all())

    def test_noise_clipping(self) -> None:
        model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1").eval()
        input_map = torch.zeros(1, 1, 12, 12)
        for value in (-6.0, 6.0):
            noise = torch.full((1, 4, 12, 12), value)
            torch.testing.assert_close(model(input_map, noise), model(input_map, noise.clamp(-5, 5)))
