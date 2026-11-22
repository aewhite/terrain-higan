"""Calibration matches measured endpoints and uses the training elevation space."""
import json

import numpy as np
import pytest
import torch

from terrain_higan.etopo.dct_scaling import dct_coefficients
from terrain_higan.projects.z10_patch_converter.calculate_stats import (
    fit_zoom_functions, main, measure_patches, predict_asinh_scale, predict_dct_log_mean,
    predict_dct_smooth_log_mean, predict_dct_smoothing_epsilon,
)
from terrain_higan.projects.z10_patch_converter.data import SAMPLING_POLICY


def test_calibration_endpoints_and_known_amplitude_change():
    patches = np.random.default_rng(8).normal(size=(12, 10, 10)) * 0.02
    original = patches.copy()
    levels = {9: measure_patches(patches), 10: measure_patches(patches * 0.5 + 7)}
    for z, amplitude in ((9, 1.0), (10, 0.5)):
        deviations = patches * amplitude
        deviations -= deviations.mean(axis=(-2, -1), keepdims=True)
        scale = levels[z]["asinh_scale"]
        np.testing.assert_allclose(np.arcsinh(deviations * scale).std(ddof=0), 1, atol=1e-9)
        np.testing.assert_allclose(levels[z]["asinh_std"], 1, atol=1e-9)
        expected_logs = np.log(np.maximum(np.abs(dct_coefficients(deviations)), 1e-12))
        np.testing.assert_allclose(levels[z]["dct_log_mean"], expected_logs.mean(axis=0).ravel()[1:])
    np.testing.assert_allclose(levels[10]["asinh_scale"], levels[9]["asinh_scale"] * 2)
    stats = json.loads(json.dumps(fit_zoom_functions(levels), allow_nan=False))
    assert len(stats["dct_log_mean"]["cells"]) == 99
    assert [0, 0] not in stats["dct_log_mean"]["cells"]
    for z in (9, 10):
        np.testing.assert_allclose(predict_asinh_scale(stats, z), levels[z]["asinh_scale"])
        np.testing.assert_allclose(predict_dct_log_mean(stats, z), levels[z]["dct_log_mean"])
    for z in (11, 14, 20):
        np.testing.assert_allclose(predict_dct_log_mean(stats, z),
                                   np.array(levels[10]["dct_log_mean"]) + (z - 10) * np.log(0.5))
        np.testing.assert_allclose(predict_asinh_scale(stats, z), levels[9]["asinh_scale"] * (z - 8))
    np.testing.assert_array_equal(patches, original)


def test_nonpositive_extrapolated_asinh_scale_is_rejected():
    levels = {z: {"asinh_scale": 11 - z, "dct_log_mean": [0.0] * 99,
                  "dct_smooth_log_mean": [0.0] * 99} for z in (9, 10)}
    with pytest.raises(ValueError, match="nonpositive"):
        predict_asinh_scale(fit_zoom_functions(levels), 11)


def test_cli_calibrates_physical_shards_and_saves_reusable_json(tmp_path):
    for z in (9, 10):
        directory = tmp_path / f"z{z}" / "10x10"
        directory.mkdir(parents=True)
        patches = np.random.default_rng(z).normal(size=(12, 10, 10)).astype(np.float32) * 50
        patches += np.linspace(-1000, 1000, 12, dtype=np.float32)[:, None, None]
        patches[0] = 0  # Selection discards flat patches.
        patches.tofile(directory / "shard-000")
        torch.save(torch.tensor([[-10., 10.], [1., 1.]]),
                   tmp_path / f"z{z}" / "patch_mean_pdf.pt")
    output = tmp_path / "calibration" / "stats.json"
    main(["--base-dir", str(tmp_path), "--output", str(output),
          "--candidates-per-level", "12", "--selected-per-level", "8", "--analysis-dir", str(tmp_path)])
    stats = json.loads(output.read_text())
    assert stats["fit_zoom_levels"] == [9, 10]
    assert stats["sampling"]["selected_per_level"] == 8
    assert stats["sampling"]["policy"] == SAMPLING_POLICY
    assert stats["minimum_patch_std"] == 1e-12
    assert set(stats["patch_mean_pdfs"]) == {"9", "10"}
    assert stats["elevation_normalization"]["std_m"] > 0
    for z in (9, 10):
        measured = stats["measured_levels"][str(z)]
        assert measured["patch_count"] == 8
        np.testing.assert_allclose(measured["asinh_std"], 1, atol=1e-9)
        np.testing.assert_allclose(predict_asinh_scale(stats, z), measured["asinh_scale"])
        np.testing.assert_allclose(predict_dct_log_mean(stats, z), measured["dct_log_mean"])


def test_measurement_excludes_low_std_patches_from_both_calibrations():
    valid = np.random.default_rng(4).normal(size=(4, 10, 10)) * 1e-8
    invalid = np.stack((np.zeros((10, 10)), valid[0] * 1e-6))
    expected = measure_patches(valid)
    actual = measure_patches(np.concatenate((invalid, valid)))
    assert actual["patch_count"] == 4
    np.testing.assert_allclose(actual["asinh_scale"], expected["asinh_scale"])
    np.testing.assert_allclose(actual["dct_log_mean"], expected["dct_log_mean"])
    with pytest.raises(ValueError, match="std >= 1e-12"):
        measure_patches(invalid)


def test_smoothed_targets_match_the_same_transform_on_extrapolated_references():
    from terrain_higan.etopo.dct_scaling import dct_basis
    from terrain_higan.projects.z10_patch_converter.spectral import patch_dct_smooth_log_magnitudes

    basis = dct_basis()
    reference = np.random.default_rng(19).normal(size=(8, 10, 10)) * 0.01
    reference -= reference.mean(axis=(-2, -1), keepdims=True)
    coefficients = dct_coefficients(reference)
    gain9 = np.exp(np.linspace(0.2, 0.7, 100).reshape(10, 10))
    z9 = basis.T @ (coefficients * gain9) @ basis
    levels = {9: measure_patches(z9), 10: measure_patches(reference)}
    stats = fit_zoom_functions(levels)
    np.testing.assert_allclose(predict_dct_smooth_log_mean(stats, 10), levels[10]["dct_smooth_log_mean"])
    for z in (11, 14, 20):
        gains = np.ones(100)
        gains[1:] = np.exp((z - 10) * np.asarray(stats["dct_log_mean"]["slope_per_zoom"]))
        extrapolated = basis.T @ (coefficients * gains.reshape(10, 10)) @ basis
        epsilon = torch.tensor(predict_dct_smoothing_epsilon(stats, z))
        measured = patch_dct_smooth_log_magnitudes(torch.tensor(extrapolated[:, None]),
                                                   torch.tensor(basis), epsilon).mean(dim=0)
        np.testing.assert_allclose(measured.numpy(), predict_dct_smooth_log_mean(stats, z), atol=1e-10)
