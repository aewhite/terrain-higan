import unittest

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.visualization.grids import _make_grid
from terrain_higan.models.upscaling import mean_preserving_bilinear, upscale_input_map_2x


@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (2, 1, 3, 5), (2, 3, 12, 15)])
def test_adjusted_bilinear_preserves_rectangular_parent_means_and_gradients(shape):
    inputs = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    output = mean_preserving_bilinear(inputs)
    torch.testing.assert_close(F.avg_pool2d(output, 2), inputs, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(upscale_input_map_2x(inputs, "mean_preserving_bilinear"), output)
    torch.testing.assert_close(upscale_input_map_2x(inputs),
                               inputs.repeat_interleave(2, -2).repeat_interleave(2, -1))
    torch.testing.assert_close(upscale_input_map_2x(inputs, "nearest"),
                               inputs.repeat_interleave(2, -2).repeat_interleave(2, -1))
    output.sum().backward()
    torch.testing.assert_close(inputs.grad, torch.full_like(inputs, 4))


class DiscretePreviewTest(unittest.TestCase):
    def test_preview_preserves_discrete_pixels_at_every_scale(self):
        x = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
        for scale in (1, 2, 3, 4, 6, 16, 24):
            with self.subTest(scale=scale):
                actual = _make_grid(x, 1, 1, scale, 0, colorize=lambda values: values)
                expected = x.repeat_interleave(scale, -2).repeat_interleave(scale, -1)
                torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)
