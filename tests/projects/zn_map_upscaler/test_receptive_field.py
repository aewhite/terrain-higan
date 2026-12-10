import unittest

import torch

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.inference.models import Upscaler
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import upscaler_layers


def _active_models():
    training = ZnUpscalerModel("c4/k5 c2/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
    for name, model, arguments in (
        ("training", training, {}),
        ("inference", Upscaler(layers=upscaler_layers(training)).eval(), {}),
    ):
        model = model.double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.01)
        yield name, model, arguments


class UpscalerReceptiveFieldTest(unittest.TestCase):
    def test_valid_stride_one_layers_reduce_the_trimmed_window_to_one_cell(self) -> None:
        from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig

        network = ZnUpscalerModel(ZnUpscalerConfig().model_layer_specs, calibration=TEST_UPSCALER_CALIBRATION)._network
        convolutions = [layer for layer in network if isinstance(layer, torch.nn.Conv2d)]
        self.assertEqual([layer.kernel_size for layer in convolutions], [(5, 5), (3, 3), (5, 5), (3, 3)] + [(1, 1)] * 3)
        self.assertEqual([layer.dilation for layer in convolutions], [(1, 1), (2, 2)] + [(1, 1)] * 5)
        self.assertEqual([layer.out_channels for layer in convolutions], [128, 128, 64, 32, 16, 4, 1])
        self.assertTrue(all(layer.stride == (1, 1) and layer.padding == (0, 0) for layer in convolutions))
        self.assertEqual(network(torch.ones(1, 6, 15, 15)).shape, (1, 1, 1, 1))

    def test_convolution_shrink_must_match_the_halo(self) -> None:
        with self.assertRaisesRegex(ValueError, "shrink the fine grid"):
            ZnUpscalerModel(layer_specs="c4/k5 c2/k3 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)

    def test_exact_parent_and_noise_support_for_every_output_phase(self) -> None:
        for name, model, arguments in _active_models():
            parents = torch.zeros(1, 1, 15, 17, dtype=torch.double, requires_grad=True)
            noise = torch.zeros(1, 4, 15, 17, dtype=torch.double, requires_grad=True)
            output = model(parents, noise, **arguments)
            for channel in range(output.shape[1]):
                for row in (2, 3):
                    for column in (4, 5):
                        with self.subTest(model=name, channel=channel, phase=(row % 2, column % 2)):
                            parent_gradient, noise_gradient = torch.autograd.grad(
                                output[0, channel, row, column], (parents, noise), retain_graph=True,
                            )
                            parent_support = torch.zeros_like(parents, dtype=torch.bool)
                            top, left = (row - 1) // 2, (column - 1) // 2
                            parent_support[..., top:top + 10, left:left + 10] = True
                            parent_support[..., top + 9 * (row % 2), left + 9 * (column % 2)] = False
                            self.assertTrue(torch.equal(parent_gradient != 0, parent_support))
                            fine_support = torch.zeros(1, 1, 30, 34, dtype=torch.uint8)
                            fine_support[..., row + 1:row + 16, column + 1:column + 16] = 1
                            noise_support = torch.nn.functional.pixel_unshuffle(fine_support, 2).bool()
                            self.assertTrue(torch.equal(noise_gradient != 0, noise_support))

    def test_outside_perturbations_cannot_change_any_output_phase(self) -> None:
        for name, model, arguments in _active_models():
            parents = torch.zeros(1, 1, 15, 17, dtype=torch.double)
            noise = torch.zeros(1, 4, 15, 17, dtype=torch.double)
            with torch.inference_mode():
                expected = model(parents, noise, **arguments)
                for row in (2, 3):
                    for column in (4, 5):
                        parent_support = torch.zeros_like(parents, dtype=torch.bool)
                        top, left = (row - 1) // 2, (column - 1) // 2
                        parent_support[..., top:top + 10, left:left + 10] = True
                        changed_parents = torch.where(parent_support, parents, 0.02)
                        changed_noise = torch.where(parent_support.expand_as(noise), noise, -0.02)
                        for change, parent_input, noise_input in (
                            ("parent", changed_parents, noise),
                            ("noise", parents, changed_noise),
                            ("both", changed_parents, changed_noise),
                        ):
                            with self.subTest(model=name, change=change, phase=(row % 2, column % 2)):
                                actual = model(parent_input, noise_input, **arguments)
                                torch.testing.assert_close(
                                    actual[..., row, column], expected[..., row, column], rtol=0, atol=0,
                                )

    def test_overlapping_parent_crops_keep_global_registration(self) -> None:
        torch.manual_seed(17)
        for name, model, arguments in _active_models():
            parents = torch.randn(1, 1, 31, 35, dtype=torch.double) * 0.01
            noise = torch.randn(1, 4, 31, 35, dtype=torch.double) * 0.01
            with torch.inference_mode():
                full = model(parents, noise, **arguments)
                for row, column in ((3, 5), (4, 6)):
                    with self.subTest(model=name, origin=(row, column)):
                        patch = model(
                            parents[..., row:row + 21, column:column + 23],
                            noise[..., row:row + 21, column:column + 23], **arguments,
                        )
                        expected = full[..., 2 * row:2 * row + 26, 2 * column:2 * column + 30]
                        torch.testing.assert_close(patch[..., 1:-1, 1:-1], expected[..., 1:-1, 1:-1],
                                                   rtol=1e-10, atol=1e-10)
                        self.assertTrue(torch.any(patch[..., 0, :] != expected[..., 0, :]))
