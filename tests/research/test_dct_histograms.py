"""Raw inputs share the residual diagnostic pipeline after mean subtraction."""
import numpy as np
import pytest

from terrain_higan.etopo.dct_scaling import dct_basis, dct_coefficients
from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.research.plot_dct_histograms import (
    DCTExtrapolation, dct_log_magnitudes, fit_asinh_scale, fit_dct_extrapolation, load_patches, normalize_dct,
    normalized_residuals, plot_dct_before_normalization, prepare_patches, save_dct_extrapolation,
)


def test_raw_preparation_uses_global_normalization_then_removes_patch_mean():
    patches = np.random.default_rng(2).normal(size=(8, 10, 10)) * 30
    patches += np.arange(8)[:, None, None] * 1000
    original = patches.copy()
    centered = prepare_patches(patches, "raw")
    np.testing.assert_allclose(centered.mean(axis=(1, 2)), 0, atol=1e-12)
    normalized = normalize_elevation(patches)
    np.testing.assert_allclose(centered, normalized - normalized.mean(axis=(1, 2), keepdims=True))
    np.testing.assert_allclose(centered.std(axis=(1, 2)),
                               patches.std(axis=(1, 2)) / load_elevation_normalization().std_m)
    np.testing.assert_allclose(prepare_patches(patches + 4000, "raw"), centered, atol=1e-12)
    np.testing.assert_array_equal(patches, original)
    scaled, mean = normalize_dct(centered)
    expected = np.log(np.maximum(np.abs(dct_coefficients(centered)), 1e-12)).reshape(len(centered), -1)[:, 1:].mean()
    np.testing.assert_allclose(mean, expected)
    np.testing.assert_allclose(scaled, centered * np.exp(-expected))
    np.testing.assert_allclose(scaled.mean(axis=(1, 2)), 0, atol=1e-12)
    np.testing.assert_allclose(prepare_patches(patches, "residual"), normalized_residuals(patches))
    with pytest.raises(ValueError, match="Unknown source"):
        prepare_patches(patches, "other")


def test_loader_balances_original_means_before_centering(tmp_path):
    directory = tmp_path / "z8" / "10x10"
    directory.mkdir(parents=True)
    patches = np.arange(600, dtype=np.float32).reshape(6, 10, 10)
    patches[0] = 0  # Flat candidates are removed before balancing.
    patches[:3].tofile(directory / "shard-000")
    patches[3:].tofile(directory / "shard-001")
    selected = load_patches(tmp_path, 8, 6, 5, 3, np.random.default_rng(1))
    assert selected.shape == (5, 10, 10)
    np.testing.assert_array_equal(np.sort(selected[:, 0, 0]), patches[1:, 0, 0])
    assert np.all(selected.mean(axis=(1, 2)) > 0)
    centered = prepare_patches(selected, "raw")
    np.testing.assert_allclose(centered.mean(axis=(1, 2)), 0, atol=1e-12)


def test_dct_preserves_signed_frequencies_and_energy():
    positions = np.arange(10) + 0.5
    basis = np.cos(np.pi / 10 * 3 * positions) * np.sqrt(2 / 10)
    patches = np.stack((np.full((10, 10), -7.0), -np.outer(basis, basis)))
    coefficients = dct_coefficients(patches)
    expected = np.zeros((2, 10, 10))
    expected[0, 0, 0] = -70.0
    expected[1, 3, 3] = -1.0
    np.testing.assert_allclose(coefficients, expected, atol=1e-12)
    np.testing.assert_allclose(np.square(coefficients).sum(axis=(1, 2)),
                               np.square(patches).sum(axis=(1, 2)))


def test_spectral_scale_ignores_dc_even_when_zero_or_dominant(monkeypatch):
    coefficients = np.full((3, 10, 10), 2.0)
    values = np.ones_like(coefficients)
    monkeypatch.setattr("terrain_higan.research.plot_dct_histograms.dct_coefficients",
                        lambda _: coefficients)
    for dc in (0.0, 1e30):
        coefficients[:, 0, 0] = dc
        scaled, mean = normalize_dct(values)
        np.testing.assert_allclose(mean, np.log(2.0))
        np.testing.assert_allclose(scaled, values / 2)


def test_extrapolation_combines_cell_and_inverse_scale_lines_and_ignores_dc():
    at10 = np.linspace(-2, 2, 99)
    slope = np.linspace(-0.3, 0.3, 99)
    pooled = {9: -4.0, 10: -4.5}
    means = {}
    for zoom in (9, 10):
        values = np.concatenate(([1e6 * zoom], at10 + (zoom - 10) * slope + pooled[zoom]))
        means[zoom] = values.reshape(10, 10)
    fit = fit_dct_extrapolation(means, pooled)
    np.testing.assert_allclose(fit.normalized_at_10, at10, atol=1e-15)
    np.testing.assert_allclose(fit.normalized_slope, slope, atol=1e-15)
    np.testing.assert_allclose(fit.log_at_10, at10 - 4.5)
    np.testing.assert_allclose(fit.log_slope, slope - 0.5)
    for zoom in (9, 10, 11, 20, 25):
        expected = at10 + (zoom - 10) * slope - 4.5 - (zoom - 10) * 0.5
        np.testing.assert_allclose(fit.predict_log_mean(zoom), expected)
    predictions = fit.predict_log_mean(np.array([10, 11, 12]))
    assert predictions.shape == (3, 99)
    # Linear log trends become a constant multiplicative ratio in magnitude.
    magnitudes = np.exp(predictions)
    np.testing.assert_allclose(magnitudes[2] / magnitudes[1], magnitudes[1] / magnitudes[0])


def test_floored_coefficients_cannot_reverse_original_cell_prediction_trend():
    means, pooled, incorrectly_restored = {}, {}, {}
    basis = dct_basis()
    for zoom, cell_log, pooled_log in ((9, -2.0, -3.0), (10, -1.0, -5.0)):
        # One sample's (0,1) is zero; its floor must not acquire a spectral
        # multiplier when reporting statistics in the original units.
        cell_mean = (np.log(1e-12) + cell_log) / 2
        other_log = (99 * pooled_log - cell_mean) / 98
        coefficients = np.full((2, 10, 10), np.exp(other_log))
        coefficients[:, 0, 0] = 0
        coefficients[:, 0, 1] = (0, np.exp(cell_log))
        patches = basis.T @ coefficients @ basis
        means[zoom] = dct_log_magnitudes(patches).mean(axis=0)
        scaled, pooled[zoom] = normalize_dct(patches)
        incorrectly_restored[zoom] = dct_log_magnitudes(scaled).mean(axis=0) + pooled[zoom]
    assert means[10][0, 1] > means[9][0, 1]
    assert incorrectly_restored[10][0, 1] < incorrectly_restored[9][0, 1]
    fit = fit_dct_extrapolation(means, pooled)
    for zoom in (9, 10):
        np.testing.assert_allclose(fit.predict_log_mean(zoom), means[zoom].ravel()[1:])
    assert fit.predict_log_mean(11)[0] > means[10][0, 1]


def test_before_normalization_grid_shows_measured_means_and_next_four_predictions(tmp_path):
    from unittest.mock import patch
    import matplotlib.pyplot as plt

    means = {z: np.arange(100).reshape(10, 10) * 0.01 - z for z in (7, 8, 9, 10)}
    fit = DCTExtrapolation(np.arange(99) * 0.01, np.full(99, -0.1), -3.0, -0.2)
    with patch.object(plt, "close"), patch("matplotlib.figure.Figure.tight_layout"), \
            patch("matplotlib.figure.Figure.savefig") as save:
        plot_dct_before_normalization(means, fit, tmp_path / "before.png", label="Raw patches")
        fig = plt.gcf()
    try:
        assert not fig.axes[0].axison
        for index in range(99):
            ax = fig.axes[index + 1]
            row, col = divmod(index + 1, 10)
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), (7, 8, 9, 10))
            np.testing.assert_allclose(ax.lines[0].get_ydata(), [means[z][row, col] for z in (7, 8, 9, 10)])
            forecast = ax.collections[1].get_offsets()
            np.testing.assert_array_equal(forecast[:, 0], (11, 12, 13, 14))
            np.testing.assert_allclose(forecast[:, 1], fit.predict_log_mean(np.arange(11, 15))[:, index])
            assert len(ax.texts) == 8
        save.assert_called_once_with(tmp_path / "before.png", dpi=150)
    finally:
        plt.close(fig)


def test_original_and_prediction_plots_use_identical_measurements_and_fit_anchors(tmp_path):
    import csv
    from unittest.mock import patch
    import matplotlib.pyplot as plt

    means = {z: np.arange(100).reshape(10, 10) * 0.01 - z for z in (7, 8, 9, 10)}
    for z in means:
        means[z][0, 1] = -4 + 0.25 * (z - 9)  # Rising low-frequency cell.
        means[z][0, 0] = 1e6  # DC must not affect the fit.
    pooled = {z: means[z].ravel()[1:].mean() for z in means}
    fit = fit_dct_extrapolation(means, pooled)
    predictions_path = tmp_path / "analysis" / "raw_dct_predictions.csv"
    with patch("terrain_higan.research.plot_dct_histograms.plt.close") as close, \
            patch("matplotlib.figure.Figure.savefig"), patch("matplotlib.figure.Figure.tight_layout"):
        plot_dct_before_normalization(means, fit, tmp_path / "before.png", label="Raw", generation="same-run")
        before = plt.gcf()
        save_dct_extrapolation(means, pooled, tmp_path, "raw", "Raw", generation="same-run",
                               predictions_path=predictions_path)
        predicted, magnitudes = [call.args[0] for call in close.call_args_list[-2:]]
    try:
        for index in range(99):
            measured = before.axes[index + 1].collections[0].get_offsets()
            predicted_ax = predicted.axes[index + 1]
            np.testing.assert_array_equal(measured, predicted_ax.collections[0].get_offsets())
            assert [text.get_text() for text in before.axes[index + 1].texts[:4]] == [
                text.get_text() for text in predicted_ax.texts]
            line = predicted_ax.lines[0]
            anchors = np.interp([9, 10], line.get_xdata(), line.get_ydata())
            np.testing.assert_allclose(anchors, measured[2:, 1])
        for figure in (before, predicted, magnitudes):
            assert "Generation: same-run" in figure._suptitle.get_text()
        with (tmp_path / "raw_dct_plot_points.csv").open() as stream:
            records = list(csv.DictReader(stream))
        assert len(records) == 14 * 99
        with predictions_path.open() as stream:
            predictions = list(csv.DictReader(stream))
        assert len(predictions) == 10 * 99
        assert predictions[0]["zoom"] == "11"
        assert float(predictions[0]["predicted_log_mean"]) == fit.predict_log_mean(11)[0]
        assert {record["generation"] for record in records} == {"same-run"}
        cell = [record for record in records if record["row"] == "0" and record["col"] == "1"]
        for record in cell:
            z = int(record["zoom"])
            np.testing.assert_allclose(float(record["mean_log_magnitude"]), -4 + 0.25 * (z - 9))
            assert record["kind"] == ("measured" if z <= 10 else "predicted")
    finally:
        for figure in (before, predicted, magnitudes):
            plt.close(figure)


def test_asinh_scale_matches_analytic_population_std_and_inverse_amplitude():
    values = np.tile([-0.02, 0.02], 100).reshape(2, 10, 10)
    original = values.copy()
    scale, achieved = fit_asinh_scale(values)
    np.testing.assert_allclose(scale, np.sinh(1) / 0.02, rtol=1e-10)
    np.testing.assert_allclose(achieved, 1.0, atol=1e-10)
    other_scale, other_achieved = fit_asinh_scale(values * 4)
    np.testing.assert_allclose(other_scale, scale / 4, rtol=1e-10)
    np.testing.assert_allclose(other_achieved, 1.0, atol=1e-10)
    np.testing.assert_array_equal(values, original)


def test_asinh_scale_fits_pooled_pixels_for_an_asymmetric_distribution():
    values = np.random.default_rng(13).exponential(size=(3, 10, 10))
    values -= values.mean(axis=(1, 2), keepdims=True)
    scale, achieved = fit_asinh_scale(values)
    transformed = np.arcsinh(values * scale)
    np.testing.assert_allclose(transformed.std(ddof=0), 1.0, atol=1e-10)
    np.testing.assert_allclose(achieved, transformed.std(ddof=0), atol=1e-12)
