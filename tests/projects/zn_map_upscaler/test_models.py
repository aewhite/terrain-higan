import unittest
import pytest

import torch
import torch.nn.functional as F

from terrain_higan.constants import TERRAIN_STATS, upscaler_sin_cos_frequencies
from terrain_higan.etopo.normalization import level_elevation_clip_range
from terrain_higan.inference.models import Upscaler
from terrain_higan.models.upscaling import mean_preserving_bilinear_2x
from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig


class ZnUpscalerModelTest(unittest.TestCase):
    def test_frequency_period_spans_critic_minus_one_to_plus_one_at_each_level(self) -> None:
        frequencies = []
        for z_level in range(1, 21):
            divisor = TERRAIN_STATS[z_level].patch_deviation_divisor
            low, high = ZnUpscalerConfig(z_level=z_level).sin_cos_frequencies
            endpoints = torch.tensor([-1., 1.], dtype=torch.float64).sinh() * divisor
            torch.testing.assert_close(torch.asinh(endpoints / divisor), torch.tensor([-1., 1.], dtype=torch.float64))
            self.assertAlmostEqual(high * (endpoints[1] - endpoints[0]).item(), 1.)
            self.assertEqual(low, high / 8.)
            frequencies.append(high)
        self.assertTrue(all(right > left for left, right in zip(frequencies, frequencies[1:])))

    def test_sinh_predictions_are_soft_compressed_and_keep_tail_gradients(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        noise = torch.zeros(1, 4, 12, 15)
        for z_level in range(1, 21):
            for value in (-6.0, 6.0):
                with self.subTest(z_level=z_level, value=value):
                    model = ZnUpscalerModel(z_level=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                    with torch.no_grad():
                        for name, parameter in model.named_parameters():
                            if "clipper" not in name:
                                parameter.zero_()
                        model._network[-1].bias.fill_(value)
                    residuals, output = model(input_map, noise).split(1, dim=1)
                    expected = model.residual_clipper(torch.tensor(value)).sinh() * TERRAIN_STATS[z_level].residual_divisor
                    torch.testing.assert_close(residuals, torch.full_like(residuals, expected))
                    self.assertTrue(torch.isfinite(output).all())
                    residuals.square().mean().backward()
                    self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model._network.parameters()))
                    self.assertGreater(value * model._network[-1].bias.grad.item(), 0)
                    inference = Upscaler(checkpoint_zoom=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                    inference.load_state_dict(model.state_dict())
                    torch.testing.assert_close(
                        inference(input_map, noise, destination_zoom=z_level), output,
                        rtol=0, atol=1e-6,
                    )

    def test_network_features_remain_coarse_until_the_middle_shuffle(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        input_map[..., 5, 6] = 0.01
        noise = torch.randn(1, 4, 12, 15) * 4
        nearest = F.interpolate(input_map, scale_factor=2, mode="nearest")
        base = mean_preserving_bilinear_2x(input_map)
        self.assertGreater((base - nearest).abs().max().item(), 0)
        for z_level in (1, 10, 11, 20):
            with self.subTest(z_level=z_level):
                expected_features = [input_map]
                for frequency in upscaler_sin_cos_frequencies(TERRAIN_STATS[z_level].patch_deviation_divisor):
                    phase = frequency * 2.0 * torch.pi * input_map
                    expected_features.extend((phase.sin(), phase.cos()))
                expected_features.append(noise.clamp(-5, 5))
                expected_features = torch.cat(expected_features, dim=1)
                training = ZnUpscalerModel(z_level=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                inference = Upscaler(checkpoint_zoom=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                inference.load_state_dict(training.state_dict())
                observed = []
                for model in (training, inference):
                    model._network.register_forward_pre_hook(
                        lambda module, inputs: observed.append(inputs[0].detach()),
                    )
                _, training_output = training(input_map, noise).split(1, dim=1)
                inference_output = inference(input_map, noise, destination_zoom=z_level)
                for features in observed:
                    torch.testing.assert_close(features, expected_features, rtol=0, atol=0)
                torch.testing.assert_close(inference_output, training_output, rtol=0, atol=1e-6)

    def test_training_and_evaluation_outputs(self) -> None:
        for z_level in (1, 10, *range(11, 21)):
            with self.subTest(z_level=z_level):
                model = ZnUpscalerModel(z_level=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                input_map = torch.randn(2, 1, 12, 15) * 0.01
                noise = torch.randn(2, 4, 12, 15)
                training_maps = model(input_map, noise)
                self.assertEqual(training_maps.shape, (2, 2, 8, 14))
                residuals, output_map = training_maps.split(1, dim=1)
                self.assertEqual(residuals.shape, (2, 1, 8, 14))
                stats = TERRAIN_STATS[z_level]
                upscaled_input = F.interpolate(input_map, scale_factor=2, mode="nearest")
                expected = (
                        upscaled_input[..., 8:-8, 8:-8]
                        + residuals
                )
                torch.testing.assert_close(output_map, model.global_clipper(expected), rtol=0, atol=0)
                model.eval()
                torch.testing.assert_close(model(input_map, noise), output_map, rtol=0, atol=0)
                self.assertEqual(model._network[0].in_channels, 9)
                self.assertIsInstance(model._network[-1], torch.nn.Conv2d)
                self.assertEqual(model._network[-1].out_channels, 1)

    def test_outputs_can_exceed_dataset_bounds_and_retain_gradients(self) -> None:
        for z_level in range(1, 21):
            lower, upper = level_elevation_clip_range(z_level)
            size = PATCH_SIZES[z_level]
            reference = PatchGenerator(z_level=z_level, patch_size=size, patch_deviation_divisor=0.1).eval()
            with torch.no_grad():
                for name, parameter in reference.named_parameters():
                    if "clipper" not in name:
                        parameter.zero_()
            for bound, direction in ((lower, -1.0), (upper, 1.0)):
                with self.subTest(z_level=z_level, bound=bound):
                    model = ZnUpscalerModel(z_level=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                    with torch.no_grad():
                        for name, parameter in model.named_parameters():
                            if "clipper" not in name:
                                parameter.zero_()
                        model._network[-1].bias.fill_(direction)
                        reference_patch, _, _ = reference(
                            torch.zeros(1, *reference.noise_shape), torch.tensor([[bound + direction]]),
                        )
                    input_map = torch.full((1, 1, 12, 15), bound)
                    noise = torch.zeros(1, 4, 12, 15)
                    _, output = model(input_map, noise).split(1, dim=1)
                    expected_residual = model.residual_clipper(torch.tensor(direction)).sinh() * TERRAIN_STATS[z_level].residual_divisor
                    expected = model.global_clipper(torch.full_like(output, bound) + expected_residual)
                    torch.testing.assert_close(output, expected)
                    torch.testing.assert_close(reference_patch, reference.global_clipper(torch.full_like(reference_patch, bound + direction)), rtol=0, atol=0)
                    # Gradient descent must still move saturated predictions inward.
                    (direction * output.mean()).backward()
                    gradient = model._network[-1].bias.grad.item()
                    self.assertTrue(torch.isfinite(torch.tensor(gradient)))
                    self.assertGreater(direction * gradient, 0)
                    model.eval()
                    torch.testing.assert_close(model(input_map, noise), output, rtol=0, atol=0)
                    inference = Upscaler(checkpoint_zoom=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                    inference.load_state_dict(model.state_dict())
                    torch.testing.assert_close(
                        inference(input_map, noise, destination_zoom=z_level), output, rtol=0, atol=0,
                    )

    def test_residual_includes_mean_preserving_detail_and_balance_gradient(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        input_map[..., 5, 6] = 0.001
        noise = torch.zeros(1, 4, 12, 15)
        nearest_parent = F.interpolate(input_map, scale_factor=2, mode="nearest")[..., 8:-8, 8:-8]
        bilinear_parent = mean_preserving_bilinear_2x(input_map)[..., 8:-8, 8:-8]
        for z_level in range(1, 21):
            with self.subTest(z_level=z_level):
                model = ZnUpscalerModel(z_level=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if "clipper" not in name:
                            parameter.zero_()
                network_outputs = []

                def capture_network_output(module, inputs, output):
                    output.retain_grad()
                    network_outputs.append(output)

                model._network.register_forward_hook(capture_network_output)
                residuals, output_map = model(input_map, noise).split(1, dim=1)
                expected_parent = bilinear_parent
                expected_residual = expected_parent - nearest_parent
                torch.testing.assert_close(residuals, expected_residual, rtol=0, atol=0)
                torch.testing.assert_close(output_map, expected_parent, rtol=0, atol=1e-10)
                block_means = F.avg_pool2d(residuals, 2, 2)
                torch.testing.assert_close(block_means, torch.zeros_like(block_means), rtol=0, atol=1e-10)
                with torch.no_grad():
                    model._network[-1].bias.fill_(0.25)
                residuals, _ = model(input_map, noise).split(1, dim=1)
                loss = (F.avg_pool2d(residuals, 2, 2) / TERRAIN_STATS[z_level].residual_divisor).square().mean()
                loss.backward()
                self.assertGreater(loss.item(), 0.0)
                self.assertTrue(bool((network_outputs[-1].grad != 0).any()))

    @pytest.mark.export
    def test_dynamic_model_export(self) -> None:
        model = ZnUpscalerModel(z_level=20, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1").eval()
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
        model = ZnUpscalerModel(z_level=1, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1").eval()
        input_map = torch.zeros(1, 1, 12, 12)
        for value in (-6.0, 6.0):
            noise = torch.full((1, 4, 12, 12), value)
            torch.testing.assert_close(model(input_map, noise), model(input_map, noise.clamp(-5, 5)))
