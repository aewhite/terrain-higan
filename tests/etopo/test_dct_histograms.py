"""DCT diagnostics plot finite log magnitudes and read final partial batches."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.etopo.plot_dct_histograms import (
    dct_coefficients,
    load_coefficients,
    plot_histograms,
    report_log_mean_changes,
)


class DctHistogramTests(unittest.TestCase):
    def test_report_means_log_before_averaging_and_extrapolates_each_cell(self):
        offsets = np.arange(100).reshape(10, 10) * 0.01
        logs9 = np.array([-25.0, -1.0, 6.0])[:, None, None] + offsets
        shift = -np.linspace(0.1, 2.0, 100).reshape(10, 10)
        values9 = np.exp(logs9) * np.array([-1, 1, -1])[:, None, None]
        values10 = np.repeat(values9 * np.exp(shift), 2, axis=0)
        values9[:, 9, 9] = 0
        values10[:, 9, 9] = 0
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report.csv"
            with patch("builtins.print"):
                report_log_mean_changes({9: values9, 10: values10}, output)
            with output.open() as report:
                records = list(csv.DictReader(report))
        self.assertEqual(len(records), 100)
        for record in records:
            row, col = int(record["row"]), int(record["col"])
            mean9 = logs9[:, row, col].mean()
            difference = shift[row, col]
            if (row, col) == (9, 9):
                mean9, difference = np.log(1e-12), 0.0
            self.assertAlmostEqual(float(record["mean_log_z9"]), mean9)
            self.assertAlmostEqual(float(record["mean_log_z10"]), mean9 + difference)
            self.assertAlmostEqual(float(record["delta_z10_minus_z9"]), difference)
            self.assertAlmostEqual(float(record["predicted_mean_log_z11"]), mean9 + 2 * difference)

    def test_constant_patch_and_signed_frequency(self):
        positions = np.arange(10) + 0.5
        basis = np.cos(np.pi / 10 * 3 * positions) * np.sqrt(2 / 10)
        patches = np.stack((np.full((10, 10), -7.0), -np.outer(basis, basis)))
        coefficients = dct_coefficients(patches)
        expected = np.zeros((2, 10, 10))
        expected[0, 0, 0] = -70.0
        expected[1, 3, 3] = -1.0
        np.testing.assert_allclose(coefficients, expected, atol=1e-6)
        np.testing.assert_allclose(
            np.square(coefficients).sum(axis=(1, 2)),
            np.square(patches).sum(axis=(1, 2)),
            rtol=1e-6,
        )

    def test_loader_normalizes_elevation_reads_shard_tails_and_honors_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "z8" / "10x10"
            directory.mkdir(parents=True)
            patches = np.arange(500, dtype=np.float32).reshape(5, 10, 10)
            patches[:2].tofile(directory / "shard-0000")
            patches[2:].tofile(directory / "shard-0001")
            np.testing.assert_allclose(
                load_coefficients(root, 8, 10),
                dct_coefficients(normalize_elevation(patches)), atol=1e-6,
            )
            np.testing.assert_allclose(
                load_coefficients(root, 8, 3),
                dct_coefficients(normalize_elevation(patches[:3])), atol=1e-6,
            )

    def test_grid_contains_three_unit_area_histograms_per_cell(self):
        rng = np.random.default_rng(42)
        values = {z: rng.normal(size=(z * 5, 10, 10)) for z in (8, 9, 10)}
        for samples in values.values():
            samples[0] = -1e6
            samples[1] = 0
            samples[:, 9, 9] = 0
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "grid.png"
            with patch("terrain_higan.etopo.plot_dct_histograms.plt.close"):
                plot_histograms(values, output, bins=12)
                figure = plt.gcf()
            try:
                self.assertTrue(output.is_file())
                self.assertEqual(len(figure.axes), 100)
                self.assertEqual(len(figure.legends), 1)
                self.assertEqual(
                    [text.get_text() for text in figure.legends[0].get_texts()],
                    ["z8", "z9", "z10"],
                )
                for index, ax in enumerate(figure.axes):
                    row, col = divmod(index, 10)
                    expected_samples = [values[z][:, row, col] for z in (8, 9, 10)]
                    if index != 0:
                        expected_samples = [
                            np.log(np.maximum(np.abs(samples), 1e-12))
                            for samples in expected_samples
                        ]
                    pooled = np.concatenate(expected_samples)
                    expected_limits = ((pooled.min(), pooled.max()) if index == 0
                                       else (-20.0, 5.0))
                    np.testing.assert_allclose(ax.get_xlim(), expected_limits)
                    self.assertEqual(len(ax.patches), 3)
                    for histogram, samples in zip(ax.patches, expected_samples):
                        xy = histogram.get_xy()
                        self.assertTrue(np.isfinite(xy).all())
                        visible = samples[(samples >= expected_limits[0]) &
                                          (samples <= expected_limits[1])]
                        self.assertAlmostEqual(
                            np.trapezoid(xy[:, 1], xy[:, 0]), float(len(visible) > 0),
                        )
                        expected_density, _ = np.histogram(
                            visible, bins=np.linspace(*expected_limits, 13), density=bool(len(visible)),
                        )
                        np.testing.assert_allclose(xy[1:-1:2, 1], expected_density)
                    edges = [histogram.get_xy()[:, 0] for histogram in ax.patches]
                    np.testing.assert_array_equal(edges[0], edges[1])
                    np.testing.assert_array_equal(edges[0], edges[2])
            finally:
                plt.close(figure)
