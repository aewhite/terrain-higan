import unittest
import pytest

import torch
import torch.nn.functional as F

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.inference.models import Upscaler
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.models import ScaledSinh, UpscalerCalibration, ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import upscaler_layers


class ZnUpscalerModelTest(unittest.TestCase):
    def test_residual_decoder_clips_extreme_activations_with_finite_inward_gradients(self) -> None:
        decoder = ScaledSinh(0.5, 2000.0)
        minimum, maximum = torch.tensor(-0.2), torch.tensor(0.3)
        raw = torch.tensor([-1000.0, -1.0, 0.0, 1.0, 1000.0], requires_grad=True)
        residual = decoder(raw, minimum, maximum)
        expected = (raw.detach().div(decoder.vs).sinh() / decoder.vh).clamp(minimum, maximum)
        torch.testing.assert_close(residual, expected)

        for sign, inward, outward in ((-1, 0, -1), (1, -1, 0)):
            gradient, = torch.autograd.grad(sign * residual.sum(), raw, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater((sign * gradient[inward]).item(), 0)
            self.assertEqual(gradient[outward].item(), 0)
            torch.testing.assert_close(gradient[1:-1], sign * raw[1:-1].div(decoder.vs).cosh()
                                       / (decoder.vs * decoder.vh))

    def test_each_convolution_receives_aligned_fine_grid_features(self) -> None:
        input_map = torch.full((1, 1, 12, 15), -1.5)
        input_map[..., 5, 6] += 0.01
        input_map[..., 5, 7] += 1e-5
        input_map[..., 9, 11] += 20.0
        input_map[..., 0, :] += 0.02
        noise = torch.randn(1, 4, 12, 15) * 4
        elevation = F.interpolate(input_map, scale_factor=2, mode="bilinear", align_corners=False)
        divisor = 0.25
        expected_features = [elevation]
        for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            differences = torch.roll(elevation, (-dy, -dx), (-2, -1)) - elevation
            expected_features.append((differences / divisor).asinh())
        fine_noise = torch.empty_like(elevation)
        for channel in range(4):
            row, column = divmod(channel, 2)
            fine_noise[:, 0, row::2, column::2] = noise[:, channel].clamp(-5, 5)
        expected_features.append(fine_noise)
        expected_features = torch.cat(expected_features, dim=1)
        training = ZnUpscalerModel(ZnUpscalerConfig().model_layer_specs, calibration=TEST_UPSCALER_CALIBRATION)
        inference = Upscaler(layers=upscaler_layers(training))
        with torch.no_grad():
            training.cardinal_difference_asinh_divisor.fill_(divisor)
        self.assertNotIn("cardinal_differences.kernel", training.state_dict())
        inference.load_state_dict(training.state_dict())
        observed = []
        for model in (training, inference):
            for layer in model._network:
                if isinstance(layer, torch.nn.Conv2d):
                    layer.register_forward_pre_hook(
                        lambda module, inputs: observed.append(inputs[0][:, -6:].detach()),
                    )
        _, _, training_output = training(input_map, noise).split(1, dim=1)
        inference_output = inference(input_map, noise)
        self.assertEqual(len(observed), 14)
        self.assertLess(observed[0][:, 1:5].abs().max().item(), 5.0)
        difference_atol = torch.finfo(elevation.dtype).eps * elevation.abs().max().item() / divisor
        for features, margin in zip(observed, (1, 3, 5, 7, 8, 8, 8) * 2):
            expected = expected_features[..., margin:-margin, margin:-margin]
            torch.testing.assert_close(features[:, :1], expected[:, :1], rtol=0, atol=0)
            torch.testing.assert_close(features[:, 1:5], expected[:, 1:5], rtol=0, atol=difference_atol)
            torch.testing.assert_close(features[:, 5:], expected[:, 5:], rtol=0, atol=0)
        torch.testing.assert_close(inference_output, training_output, rtol=0, atol=1e-6)

    def test_training_and_evaluation_outputs(self) -> None:
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
        input_map = torch.randn(2, 1, 12, 15) * 0.01
        noise = torch.randn(2, 4, 12, 15)
        training_maps = model(input_map, noise)
        self.assertEqual(training_maps.shape, (2, 3, 8, 14))
        _, residuals, output_map = training_maps.split(1, dim=1)
        self.assertEqual(residuals.shape, (2, 1, 8, 14))
        upscaled_input = F.interpolate(input_map, scale_factor=2, mode="bilinear", align_corners=False)
        expected = (
                upscaled_input[..., 8:-8, 8:-8]
                + residuals
        )
        torch.testing.assert_close(output_map, expected, rtol=0, atol=0)
        model.eval()
        torch.testing.assert_close(model(input_map, noise), output_map, rtol=0, atol=0)
        self.assertEqual(model._network[0].in_channels, 6)
        self.assertIsInstance(model._network[-1], torch.nn.Conv2d)
        self.assertEqual(model._network[-1].out_channels, 1)

    def test_zero_residual_uses_bilinear_parent_and_balance_gradient(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        input_map[..., 5, 6] = 0.001
        noise = torch.zeros(1, 4, 12, 15)
        baseline_parent = F.interpolate(
            input_map, scale_factor=2, mode="bilinear", align_corners=False,
        )[..., 8:-8, 8:-8]
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
        with torch.no_grad():
            for parameter in model._network.parameters():
                parameter.zero_()
        network_outputs = []

        def capture_network_output(module, inputs, output):
            output.retain_grad()
            network_outputs.append(output)

        model._network.register_forward_hook(capture_network_output)
        _, residuals, output_map = model(input_map, noise).split(1, dim=1)
        torch.testing.assert_close(residuals, torch.zeros_like(baseline_parent), rtol=0, atol=0)
        torch.testing.assert_close(output_map, baseline_parent, rtol=0, atol=1e-10)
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
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION).eval()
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
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION).eval()
        input_map = torch.zeros(1, 1, 12, 12)
        for value in (-6.0, 6.0):
            noise = torch.full((1, 4, 12, 12), value)
            torch.testing.assert_close(model(input_map, noise), model(input_map, noise.clamp(-5, 5)))


def test_calibration_controls_decoder_feature_scale_and_clipping(tmp_path, write_calibration):
    config = ZnUpscalerConfig(analysis_dir=tmp_path)
    calibration = write_calibration(config)
    model = ZnUpscalerModel(config.model_layer_specs, calibration=UpscalerCalibration.from_patch_calibration(calibration))
    assert model.cardinal_difference_asinh_divisor.item() == pytest.approx(calibration.cardinal_difference_asinh_divisor)

    parents = torch.full((1, 1, 12, 15), 0.9)
    noise = torch.zeros(1, 4, 12, 15)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model._network[-1].bias.fill_(0.15)
    raw, residual, output = model(parents, noise).split(1, dim=1)
    expected = torch.sinh(raw / 1.5) / 4.0
    torch.testing.assert_close(residual, expected)
    torch.testing.assert_close(output, parents[..., :8, :14] + expected)

    with torch.no_grad():
        model._network[-1].bias.fill_(3.0)
    _, residual, output = model(parents, noise).split(1, dim=1)
    torch.testing.assert_close(residual, torch.full_like(residual, calibration.ranges.residual.maximum))
    torch.testing.assert_close(output, torch.full_like(output, calibration.ranges.elevation.maximum))
    output.mean().backward()
    assert model._network[-1].bias.grad.item() > 0
    assert not model.cardinal_difference_asinh_divisor.requires_grad
    assert not list(model.output_response.parameters())
