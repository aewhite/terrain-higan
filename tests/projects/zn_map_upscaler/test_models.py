import math
import unittest
import pytest

import torch
import torch.nn.functional as F

from terrain_higan.inference.models import Upscaler
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel, upscaler_sin_cos_frequencies
from terrain_higan.projects.zn_map_upscaler.save import upscaler_layers


def test_single_head_parent_projection_after_clipping():
    model = ZnUpscalerModel("c8/k5 c4/k3/d2 c2/k5 c1/k3", preserve_parent_mean=True)
    parents = torch.randn(2, 1, 12, 15) * 0.1 + 0.1
    noise = torch.randn(2, 4, 12, 15)
    with torch.no_grad():
        model.global_clipper.max_x.fill_(0.05)
    raw, residual, terrain = model(parents, noise).chunk(3, dim=1)
    assert raw.shape[1] == 1
    torch.testing.assert_close(F.avg_pool2d(terrain, 2), parents[..., 4:-4, 4:-4])
    torch.testing.assert_close(F.avg_pool2d(residual, 2), torch.zeros_like(parents[..., 4:-4, 4:-4]))
    torch.testing.assert_close(model.eval()(parents, noise), terrain)


class ZnUpscalerModelTest(unittest.TestCase):
    def test_frequency_uses_a_quarter_cycle_per_typical_step(self) -> None:
        log_step = torch.tensor(math.log(0.125))
        low, high = upscaler_sin_cos_frequencies(log_step)
        torch.testing.assert_close(high * log_step.exp(), torch.tensor(0.25))
        torch.testing.assert_close(low * 8, high)
        _, high_after_doubling = upscaler_sin_cos_frequencies(log_step + math.log(2))
        torch.testing.assert_close(high_after_doubling, high / 2)

    def test_each_convolution_receives_aligned_fine_grid_features(self) -> None:
        input_map = torch.zeros(1, 1, 12, 15)
        input_map[..., 5, 6] = 0.01
        noise = torch.randn(1, 4, 12, 15) * 4
        elevation = F.interpolate(input_map, scale_factor=2, mode="bilinear", align_corners=False)
        expected_features = [elevation]
        high = torch.tensor(2.0)
        for frequency in (high / 8, high):
            phase = frequency * 2.0 * torch.pi * elevation
            expected_features.extend((phase.sin(), phase.cos()))
        fine_noise = torch.empty_like(elevation)
        for channel in range(4):
            row, column = divmod(channel, 2)
            fine_noise[:, 0, row::2, column::2] = noise[:, channel].clamp(-5, 5)
        expected_features.append(fine_noise)
        expected_features = torch.cat(expected_features, dim=1)
        training = ZnUpscalerModel(ZnUpscalerConfig().model_layer_specs)
        inference = Upscaler(layers=upscaler_layers(training))
        with torch.no_grad():
            training.log_pixel_step.fill_(math.log(0.125))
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
        for features, margin in zip(observed, (1, 3, 5, 7, 8, 8, 8) * 2):
            expected = expected_features[..., margin:-margin, margin:-margin]
            torch.testing.assert_close(features, expected, rtol=0, atol=0)
        torch.testing.assert_close(inference_output, training_output, rtol=0, atol=1e-6)

    def test_training_and_evaluation_outputs(self) -> None:
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3")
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
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3")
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
        parent_cells = input_map[..., 4:-4, 4:-4]
        model.preserve_parent_mean = True
        _, _, exact_output = model(input_map, noise).split(1, dim=1)
        correction = parent_cells - F.avg_pool2d(baseline_parent, 2)
        expected = baseline_parent + correction.repeat_interleave(2, -2).repeat_interleave(2, -1)
        torch.testing.assert_close(exact_output, expected, rtol=0, atol=0)
        torch.testing.assert_close(F.avg_pool2d(exact_output, 2), parent_cells)
        model.preserve_parent_mean = False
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
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3").eval()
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
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3").eval()
        input_map = torch.zeros(1, 1, 12, 12)
        for value in (-6.0, 6.0):
            noise = torch.full((1, 4, 12, 12), value)
            torch.testing.assert_close(model(input_map, noise), model(input_map, noise.clamp(-5, 5)))


def test_calibration_controls_decoder_frequency_and_clipping(tmp_path, write_calibration):
    config = ZnUpscalerConfig(analysis_dir=tmp_path)
    calibration = write_calibration(config)
    model = ZnUpscalerModel(config.model_layer_specs, calibration=calibration)
    _, high = upscaler_sin_cos_frequencies(model.log_pixel_step)
    assert high.item() == pytest.approx(calibration.sin_cos.high_frequency)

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
    assert not model.log_pixel_step.requires_grad
    assert not list(model.output_response.parameters())
