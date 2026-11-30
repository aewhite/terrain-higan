import unittest

import torch

from terrain_higan.visualization.grids import _make_grid


class DiscretePreviewTest(unittest.TestCase):
    def test_preview_preserves_discrete_pixels_at_every_scale(self):
        x = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
        for scale in (1, 2, 3, 4, 6, 16, 24):
            with self.subTest(scale=scale):
                actual = _make_grid(x, 1, 1, scale, 0, colorize=lambda values: values)
                expected = x.repeat_interleave(scale, -2).repeat_interleave(scale, -1)
                torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)
