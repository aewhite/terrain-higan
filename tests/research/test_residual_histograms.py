"""Sampling and reconstruction invariants for the one-off residual analysis."""
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from terrain_higan.research.plot_dct_histograms import (
    balanced_indices, normalized_residuals,
    sample_patches, save_plots, plot_dct_means, plot_raw_std,
    normalize_dct, prepare_patches, ZOOMS,
)
from terrain_higan.etopo.dct_scaling import dct_coefficients


def test_balancing_exhausts_sparse_bins_and_redistributes_without_duplicates():
    means = np.repeat([0., 10., 20.], [2, 100, 100])
    indices = balanced_indices(means, 42, 3, np.random.default_rng(7))
    assert len(np.unique(indices)) == 42
    np.testing.assert_array_equal(np.bincount(means[indices].astype(int) // 10), [2, 20, 20])
    with pytest.raises(ValueError, match="nonflat"):
        balanced_indices(means, 203, 3, np.random.default_rng(7))


def test_sampling_is_reproducible_unique_and_spans_shards():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        directory = root / "z7" / "10x10"
        directory.mkdir(parents=True)
        patches = np.arange(2000, dtype=np.float32).reshape(20, 10, 10)
        patches[:7].tofile(directory / "shard-0")
        patches[7:].tofile(directory / "shard-1")
        samples = sample_patches(root, 7, 15, np.random.default_rng(3))
        again = sample_patches(root, 7, 15, np.random.default_rng(3))
        np.testing.assert_array_equal(samples, again)
        assert len(np.unique(samples[:, 0, 0])) == 15
        assert (samples[:, 0, 0] < 700).any()
        assert (samples[:, 0, 0] >= 700).any()


def test_residual_reconstructs_standardized_base_and_is_affine_invariant():
    patches = np.random.default_rng(0).normal(size=(8, 10, 10))
    residual = normalized_residuals(patches)
    base = (patches - patches.mean(axis=(1, 2), keepdims=True)) / patches.std(axis=(1, 2), keepdims=True)
    coarse = F.avg_pool2d(torch.from_numpy(base[:, None]), 2)
    baseline = coarse[:, 0].numpy().repeat(2, axis=1).repeat(2, axis=2)
    np.testing.assert_allclose(baseline + residual, base, atol=1e-14)
    np.testing.assert_allclose(normalized_residuals(patches * 3 + 100), residual, atol=1e-13)
    np.testing.assert_allclose(residual.mean(axis=(1, 2)), 0, atol=1e-14)
    np.testing.assert_allclose(
        residual.reshape(8, 5, 2, 5, 2).mean(axis=(2, 4)), 0, atol=1e-14,
    )
    with pytest.raises(ValueError, match="Flat"):
        normalized_residuals(np.ones((1, 10, 10)))


def test_spectral_normalization_uses_one_scalar_and_centers_pooled_log_dct():
    for z in ZOOMS:
        residuals = np.random.default_rng(z).normal(size=(8, 10, 10)) * z
        original = residuals.copy()
        scaled, mean = normalize_dct(residuals)
        expected_mean = np.log(np.abs(dct_coefficients(residuals))).reshape(len(residuals), -1)[:, 1:].mean()
        np.testing.assert_allclose(mean, expected_mean)
        np.testing.assert_allclose(scaled, residuals * np.exp(-expected_mean))
        np.testing.assert_allclose(np.log(np.abs(dct_coefficients(scaled))).reshape(len(scaled), -1)[:, 1:].mean(), 0, atol=1e-12)
        np.testing.assert_array_equal(residuals, original)


def test_dct_mean_grid_shares_linear_ranges_and_preserves_values(tmp_path):
    from unittest.mock import patch
    import matplotlib.pyplot as plt

    logs = {z: np.arange(200).reshape(2, 10, 10) * 0.1 - z for z in ZOOMS}
    for z in ZOOMS:
        logs[z][:, 0, 0] = 1e6 if z % 2 else -1e6
    with patch.object(plt, "close"), patch("matplotlib.figure.Figure.tight_layout"), \
            patch("matplotlib.figure.Figure.savefig"):
        plot_dct_means(logs, tmp_path / "means.png")
        fig = plt.gcf()
    try:
        assert len(fig.axes) == 100
        assert not fig.axes[0].axison
        assert len(fig.axes[0].lines) == 0
        ac_means = np.stack([logs[z].mean(axis=0).ravel()[1:] for z in ZOOMS])
        padding = np.ptp(ac_means) * 0.1
        np.testing.assert_allclose(fig.axes[1].get_ylim(),
                                   (ac_means.min() - padding, ac_means.max() + padding))
        for index, ax in enumerate(fig.axes):
            if index == 0:
                continue
            np.testing.assert_allclose(ax.get_xlim(), fig.axes[1].get_xlim())
            np.testing.assert_allclose(ax.get_ylim(), fig.axes[1].get_ylim())
            assert ax.get_xscale() == ax.get_yscale() == "linear"
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), ZOOMS)
            row, col = divmod(index, 10)
            expected = [logs[z][:, row, col].mean() for z in ZOOMS]
            np.testing.assert_allclose(ax.lines[0].get_ydata(), expected)
            assert ax.get_ylim()[0] < min(expected) <= max(expected) < ax.get_ylim()[1]
    finally:
        plt.close(fig)


def test_raw_residual_std_plot_shows_linear_and_natural_log_values(tmp_path):
    from unittest.mock import patch
    import matplotlib.pyplot as plt

    stds = {7: 0.8, 8: 0.4, 9: 0.2, 10: 0.1}
    with patch("terrain_higan.research.plot_dct_histograms.plt.close"):
        plot_raw_std(stds, tmp_path / "std.png")
        fig = plt.gcf()
    try:
        assert len(fig.axes) == 2
        expected = np.array([stds[z] for z in ZOOMS])
        for ax, values in zip(fig.axes, (expected, np.log(expected))):
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), ZOOMS)
            np.testing.assert_allclose(ax.lines[0].get_ydata(), values)
            assert ax.get_yscale() == "linear"
            assert [text.get_text() for text in ax.texts] == [f"{x:.6g}" for x in values]
    finally:
        plt.close(fig)


@pytest.mark.diagnostics
@pytest.mark.parametrize("source", ["raw", "residual"])
def test_plots_and_statistics_include_every_frequency(tmp_path, source):
    import csv
    residuals = {z: prepare_patches(np.random.default_rng(z).normal(size=(4, 10, 10)), source)
                 for z in ZOOMS}
    residuals[7][0] = 0  # Exact zeros are excluded from residual log statistics.
    original_dct_means = {z: np.log(np.maximum(np.abs(dct_coefficients(x)), 1e-12)).reshape(len(x), -1)[:, 1:].mean()
                          for z, x in residuals.items()}
    scaled_residuals = {z: x * np.exp(-original_dct_means[z]) for z, x in residuals.items()}
    prefix = "raw" if source == "raw" else "residual"
    save_plots(residuals, tmp_path, bins=8, source=source)
    assert (tmp_path / ("raw_patches.png" if source == "raw" else "residuals.png")).is_file()
    assert (tmp_path / f"{prefix}_dct.png").is_file()
    assert (tmp_path / f"{prefix}_dct_means_after_spectral_normalization.png").is_file()
    assert (tmp_path / f"{prefix}_dct_means_before_normalization.png").is_file()
    assert (tmp_path / f"{prefix}_log_std.png").is_file()
    assert (tmp_path / f"{prefix}_log_scale.png").is_file()
    assert (tmp_path / f"{prefix}_dct_normalization.png").is_file()
    assert (tmp_path / f"{prefix}_raw_std.png").is_file()
    assert (tmp_path / f"{prefix}_asinh_scales.png").is_file()
    with (tmp_path / f"{prefix}_asinh_scales.csv").open() as stream:
        asinh_scales = list(csv.DictReader(stream))
    assert [int(row["zoom"]) for row in asinh_scales] == list(ZOOMS)
    for row in asinh_scales:
        scale = float(row["s"])
        values = residuals[int(row["zoom"])]
        assert int(row["pixel_count"]) == values.size
        np.testing.assert_allclose(np.arcsinh(values * scale).std(ddof=0), 1.0, atol=1e-9)
        np.testing.assert_allclose(float(row["achieved_std"]), 1.0, atol=1e-9)
        np.testing.assert_allclose(float(row["ln_s"]), np.log(scale))
        np.testing.assert_allclose(float(row["divisor"]), 1.0 / scale)
    assert (tmp_path / f"{prefix}_dct_log_predictions.png").is_file()
    assert (tmp_path / f"{prefix}_dct_magnitude_predictions.png").is_file()
    with (tmp_path / f"{prefix}_dct_fits.csv").open() as stream:
        fits = list(csv.DictReader(stream))
    assert len(fits) == 99
    assert all((int(row["row"]), int(row["col"])) != (0, 0) for row in fits)
    raw_means = {z: np.log(np.maximum(np.abs(dct_coefficients(residuals[z])), 1e-12)).mean(axis=0)
                 for z in (9, 10)}
    for record in fits:
        row, col = int(record["row"]), int(record["col"])
        np.testing.assert_allclose(float(record["log_at_10"]), raw_means[10][row, col])
        np.testing.assert_allclose(float(record["log_slope"]), raw_means[10][row, col] - raw_means[9][row, col])
    with (tmp_path / f"{prefix}_dct_predictions.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 990
    for row in predictions:
        index = int(row["row"]) * 10 + int(row["col"]) - 1
        fit = fits[index]
        expected = float(fit["log_at_10"]) + (int(row["zoom"]) - 10) * float(fit["log_slope"])
        np.testing.assert_allclose(float(row["predicted_log_mean"]), expected)
        np.testing.assert_allclose(float(row["geometric_mean_magnitude"]), np.exp(expected))
    with (tmp_path / f"{prefix}_scales.csv").open() as stream:
        scales = list(csv.DictReader(stream))
    assert len(scales) == 4
    for row in scales:
        zoom = int(row["zoom"])
        raw_std = residuals[zoom].std(ddof=0)
        np.testing.assert_allclose(float(row["raw_std"]), raw_std)
        np.testing.assert_allclose(float(row["raw_ln_std"]), np.log(raw_std))
        original = scaled_residuals[zoom]
        expected_std = original.std(ddof=0)
        np.testing.assert_allclose(float(row["std"]), expected_std)
        np.testing.assert_allclose(float(row["ln_std"]), np.log(expected_std))
        np.testing.assert_allclose(float(row["mean"]), original.mean(), atol=1e-14)
        assert int(row["zero_count"]) == np.count_nonzero(original == 0)
        expected_scale = np.exp(np.log(np.abs(original[original != 0])).mean())
        np.testing.assert_allclose(float(row["geometric_scale"]), expected_scale)
        np.testing.assert_allclose(float(row["mean_log_abs"]), np.log(expected_scale))
        np.testing.assert_allclose(float(row["original_dct_log_mean"]), original_dct_means[zoom])
        np.testing.assert_allclose(float(row[f"{prefix}_multiplier"]), np.exp(-original_dct_means[zoom]))
        expected_dct_mean = np.log(np.maximum(np.abs(dct_coefficients(original)), 1e-12)).reshape(len(original), -1)[:, 1:].mean()
        np.testing.assert_allclose(float(row["scaled_dct_log_mean"]), expected_dct_mean, atol=1e-12)
    with (tmp_path / "statistics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 404
    residual_rows = [row for row in rows if row["distribution"] == f"ln_abs_{prefix}"]
    assert len(residual_rows) == 4
    for row in residual_rows:
        values = scaled_residuals[int(row["zoom"])]
        expected = np.log(np.abs(values[values != 0]))
        assert int(row["count"]) == expected.size
        np.testing.assert_allclose(
            [float(row[key]) for key in ("min", "max", "mean")],
            [expected.min(), expected.max(), expected.mean()],
        )
    assert all(np.isfinite(float(row[key])) for row in rows for key in ("min", "max", "mean"))
    dct_logs = {z: np.log(np.maximum(np.abs(dct_coefficients(x)), 1e-12))
                for z, x in scaled_residuals.items()}
    for row in rows:
        if row["distribution"] == "ln_abs_dct":
            values = dct_logs[int(row["zoom"])][:, int(row["row"]), int(row["col"])]
            np.testing.assert_allclose(float(row["mean"]), values.mean())
    assert sum(row["row"] == "0" and row["col"] == "0" for row in rows) == 4
