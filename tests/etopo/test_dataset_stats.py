"""Training calibration scans complete shards and preserves physical elevations."""
import json

import numpy as np
import pytest
import torch

from terrain_higan.dataset_stats import load_dataset_stats, load_elevation_normalization
from terrain_higan.etopo import generate_dataset_stats as builder


def test_generate_stats_scans_tail_and_replaces_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "DEFAULT_ETOPO_BASE_DIR", tmp_path / "patches")
    monkeypatch.setattr(builder, "DEFAULT_STATS_DIR", tmp_path / "stats")
    import terrain_higan.dataset_stats as storage
    monkeypatch.setattr(storage, "DEFAULT_STATS_DIR", tmp_path / "stats")
    monkeypatch.setattr(builder, "BATCH_SIZE", 2)
    path = tmp_path / "patches/z0/3x3/shard-000"
    path.parent.mkdir(parents=True)
    raw = np.arange(27, dtype=np.float32).reshape(3, 1, 3, 3)
    raw.tofile(path)
    builder.generate_dataset_stats(0)
    stats = load_dataset_stats(0)
    assert stats.dataset_sample_count == 3
    assert stats.elevation_mean_m == pytest.approx(raw.mean())
    assert stats.elevation_std_m == pytest.approx(raw.std())
    assert stats.dataset_maximum_value == pytest.approx((26 - raw.mean()) / raw.std())
    (raw + 100).tofile(path)
    builder.generate_dataset_stats(0)
    assert load_dataset_stats(0).elevation_mean_m == pytest.approx(raw.mean() + 100)
    assert (tmp_path / "stats/z0/patch_mean_pdf.pt").is_file()
    load_dataset_stats.cache_clear()


def test_normalization_uses_z0_despite_different_level_moments(tmp_path, monkeypatch):
    from dataclasses import asdict, replace
    import terrain_higan.dataset_stats as storage
    from terrain_higan.inference.units import normalize_elevation, denormalize_elevation

    z0 = replace(storage.TERRAIN_STATS[0], elevation_mean_m=-100, elevation_std_m=50)
    z1 = replace(storage.TERRAIN_STATS[1], elevation_mean_m=200, elevation_std_m=20)
    monkeypatch.setattr(storage, "DEFAULT_STATS_DIR", tmp_path)
    storage.load_dataset_stats.cache_clear()
    for stats in (z0, z1):
        path = tmp_path / f"z{stats.z_level}"
        path.mkdir()
        (path / "stats.json").write_text(json.dumps({"format_version": 3, "stats": asdict(stats)}))
    values = np.array([-100., 0., 200.])
    np.testing.assert_allclose(normalize_elevation(values), (values + 100) / 50)
    np.testing.assert_allclose(denormalize_elevation(normalize_elevation(values)), values)
    assert load_elevation_normalization().mean_m == z0.elevation_mean_m
    assert load_dataset_stats(1).elevation_mean_m == z1.elevation_mean_m
    storage.load_dataset_stats.cache_clear()


@pytest.mark.parametrize("z", [0, 1, 10, 11, 12, 20])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("calibration_count", [5, 7])
def test_level_calibration_matches_raw_population_and_residuals(z, device, calibration_count, tmp_path, monkeypatch):
    import torch
    import torch.nn.functional as F
    import terrain_higan.dataset_stats as storage
    from terrain_higan.etopo.dct_scaling import DCTPatchTransform
    from terrain_higan.dataset_stats import load_dct_log_magnitude_shift
    from terrain_higan.models.zn_training_constants import PATCH_SIZES

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    shift = np.asarray(load_dct_log_magnitude_shift())
    monkeypatch.setattr(builder, "compute_dct_shift", lambda **kwargs: shift)
    monkeypatch.setattr(builder, "CALIBRATION_PATCHES", calibration_count)
    if z > 11:
        shift_path = tmp_path / "stats/z11/stats.json"
        shift_path.parent.mkdir(parents=True)
        shift_path.write_text(json.dumps({"dct_log_magnitude_shift": shift.tolist()}))
    size = PATCH_SIZES[z]
    source_z = min(z, 10)
    root = tmp_path / "patches"
    monkeypatch.setattr(builder, "DEFAULT_ETOPO_BASE_DIR", root)
    monkeypatch.setattr(builder, "DEFAULT_STATS_DIR", tmp_path / "stats")
    monkeypatch.setattr(storage, "DEFAULT_STATS_DIR", tmp_path / "stats")
    monkeypatch.setattr(builder, "BATCH_SIZE", 3)
    path = root / f"z{source_z}/{size}x{size}/shard-000"
    path.parent.mkdir(parents=True)
    raw = np.random.default_rng(17).normal(size=(7, 1, size, size)).astype(np.float32) * 100
    raw[:3].tofile(path)
    raw[3:].tofile(path.with_name("shard-001"))
    target = raw.astype(np.float64)
    if z > 10:
        target = DCTPatchTransform(shift, z)(target)
    parent = (target.mean((2, 3), keepdims=True) if z == 0 else
              F.avg_pool2d(torch.from_numpy(target), 2, 2).repeat_interleave(2, -1).repeat_interleave(2, -2).numpy())
    if z > 0:
        z0_path = root / "z0/3x3/shard-000"
        z0_path.parent.mkdir(parents=True)
        (np.arange(27, dtype=np.float32) * 7 - 50).tofile(z0_path)
    builder.generate_dataset_stats(z, device=device)
    normalization = load_elevation_normalization()
    assert (tmp_path / "stats/z0/stats.json").is_file()
    assert json.loads((tmp_path / "stats/z0/stats.json").read_text())["format_version"] == 3
    stats = storage.load_dataset_stats(z)
    assert stats.dataset_sample_count == len(raw)
    assert stats.elevation_mean_m == pytest.approx(target.mean())
    assert stats.elevation_std_m == pytest.approx(target.std())
    assert stats.dataset_minimum_raw_residual == pytest.approx((target - parent).min() / normalization.std_m)
    assert stats.dataset_maximum_raw_residual == pytest.approx((target - parent).max() / normalization.std_m)
    deviations = (target - target.mean((2, 3), keepdims=True)) / normalization.std_m
    assert stats.dataset_minimum_patch_deviation == pytest.approx(deviations.min())
    assert stats.dataset_maximum_patch_deviation == pytest.approx(deviations.max())
    residuals = (target - parent) / normalization.std_m
    ids = np.random.default_rng(builder.SAMPLE_SEED).choice(len(raw), calibration_count, replace=False)
    assert np.arcsinh(deviations[ids] / stats.patch_deviation_divisor).std() == pytest.approx(1)
    assert np.arcsinh(residuals[ids] / stats.residual_divisor).std() == pytest.approx(1)
    document = json.loads((tmp_path / f"stats/z{z}/stats.json").read_text())
    assert document["calibration_patch_count"] == calibration_count
    pdf_path = tmp_path / f"stats/z{z}/patch_mean_pdf.pt"
    pdf = torch.load(pdf_path, weights_only=True)
    assert pdf.shape == (2, 4096)
    assert torch.isfinite(pdf).all() and (pdf[1] >= 0).all()
    grid_step = (pdf[0, -1] - pdf[0, 0]) / (pdf.shape[1] - 1)
    assert (pdf[1].sum() * grid_step).item() == pytest.approx(1, abs=1e-6)
    builder.generate_dataset_stats(z, device=device)
    torch.testing.assert_close(torch.load(pdf_path, weights_only=True), pdf, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_dct_shift_samples_all_shards_and_averages_orientations(device, tmp_path, monkeypatch):
    from terrain_higan.etopo.dct_scaling import dct_basis
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr(builder, "DEFAULT_ETOPO_BASE_DIR", tmp_path)
    monkeypatch.setattr(builder, "DCT_SAMPLE_PATCHES", 5)
    monkeypatch.setattr(builder, "BATCH_SIZE", 2)
    rng = np.random.default_rng(8)
    coefficients = rng.normal(size=(9, 10, 10)) * 100
    coefficients[0] = 0  # Include an exactly flat patch, exercising the log floor.
    basis = dct_basis()
    raw = (basis.T @ coefficients @ basis).astype(np.float32)
    # Two distinct orientation-dependent attenuations; averaging must mix them.
    gain = np.exp(-0.1 - 0.03 * np.arange(10)[:, None] - 0.07 * np.arange(10)[None, :])
    fine = (basis.T @ (coefficients * gain) @ basis).astype(np.float32)
    for z, values in ((9, raw), (10, fine)):
        path = tmp_path / f"z{z}/10x10"
        path.mkdir(parents=True)
        values[:3].tofile(path / "shard-000")
        values[3:].tofile(path / "shard-001")
    ids = np.random.default_rng(builder.SAMPLE_SEED).choice(9, 5, replace=False)
    normalization = load_elevation_normalization()
    means = []
    for values in (raw, fine):
        normalized = (values[ids].astype(np.float64) - normalization.mean_m) / normalization.std_m
        normalized -= normalized.mean((-2, -1), keepdims=True)
        logs = []
        for k in range(4):
            rotated = np.rot90(normalized, k, axes=(-2, -1))
            for oriented in (rotated, rotated[..., ::-1]):
                logs.append(np.log(np.maximum(np.abs(basis @ oriented @ basis.T), 1e-12)))
        means.append(np.mean(logs, axis=(0, 1)))
    expected = means[1] - means[0]
    expected[0, 0] = 0
    actual = builder.compute_dct_shift(device=device)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(actual, actual.T, atol=1e-12)
    np.testing.assert_array_equal(builder.compute_dct_shift(device=device), actual)
    monkeypatch.setattr(builder, "DCT_SAMPLE_PATCHES", 10)
    with pytest.raises(ValueError, match="needs 10 patches"):
        builder.compute_dct_shift(device=device)
    assert not list(tmp_path.rglob("*.json"))


def test_z11_stats_save_shift_and_higher_levels_only_reuse_it(tmp_path, monkeypatch):
    import terrain_higan.dataset_stats as storage
    from terrain_higan.etopo.dct_scaling import real_targets
    monkeypatch.setattr(builder, "DEFAULT_ETOPO_BASE_DIR", tmp_path / "patches")
    monkeypatch.setattr(builder, "DEFAULT_STATS_DIR", tmp_path / "stats")
    monkeypatch.setattr(storage, "DEFAULT_STATS_DIR", tmp_path / "stats")
    monkeypatch.setattr(builder, "DCT_SAMPLE_PATCHES", 4)
    for z, size in ((0, 3), (9, 10), (10, 10)):
        path = tmp_path / f"patches/z{z}/{size}x{size}/shard-000"
        path.parent.mkdir(parents=True)
        values = np.random.default_rng(31).normal(size=(6, 1, size, size)).astype(np.float32)
        (values * (2 if z == 9 else 1)).tofile(path)
    builder.generate_dataset_stats(11)
    document = json.loads((tmp_path / "stats/z11/stats.json").read_text())
    shift = document["dct_log_magnitude_shift"]
    assert np.asarray(shift).shape == (10, 10) and shift[0][0] == 0
    assert (np.asarray(shift).ravel()[1:] < 0).all()
    patches = torch.randn(2, 1, 10, 10)
    target_before = real_targets(patches, 20)
    # No z9 read or estimation is allowed for higher levels.
    def unexpected_estimation():
        raise AssertionError("Recomputed shifts above z11")
    monkeypatch.setattr(builder, "compute_dct_shift", unexpected_estimation)
    (tmp_path / "patches/z9/10x10/shard-000").unlink()
    builder.generate_dataset_stats(20)
    assert "dct_log_magnitude_shift" not in json.loads((tmp_path / "stats/z20/stats.json").read_text())
    torch.testing.assert_close(real_targets(patches, 20), target_before)
    assert sorted(str(p.relative_to(tmp_path / "stats")) for p in (tmp_path / "stats").rglob("*") if p.is_file()) == [
        "z0/patch_mean_pdf.pt", "z0/stats.json", "z11/patch_mean_pdf.pt", "z11/stats.json",
        "z20/patch_mean_pdf.pt", "z20/stats.json",
    ]
    (tmp_path / "stats/z11/stats.json").unlink()
    with pytest.raises(ValueError, match="generate_dataset_stats 11 first"):
        builder.generate_dataset_stats(12)


def test_flat_dct_coefficients_use_floor_without_nonfinite_shifts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(builder, "DEFAULT_ETOPO_BASE_DIR", tmp_path)
    monkeypatch.setattr(builder, "DCT_SAMPLE_PATCHES", 3)
    for z in (9, 10):
        path = tmp_path / f"z{z}/10x10/shard-000"
        path.parent.mkdir(parents=True)
        np.full((3, 10, 10), z, dtype=np.float32).tofile(path)
    shift = builder.compute_dct_shift()
    np.testing.assert_array_equal(shift, np.zeros((10, 10)))
    assert "Unexpected nonnegative AC shifts" in capsys.readouterr().out


def test_existing_old_stats_are_rejected_without_automatic_migration(tmp_path, monkeypatch):
    import terrain_higan.dataset_stats as storage
    monkeypatch.setattr(builder, "DEFAULT_STATS_DIR", tmp_path)
    monkeypatch.setattr(storage, "DEFAULT_STATS_DIR", tmp_path)
    storage.load_dataset_stats.cache_clear()
    path = tmp_path / "z0/stats.json"
    path.parent.mkdir()
    original = json.dumps({"format_version": 1})
    path.write_text(original)
    with pytest.raises(ValueError, match="Regenerate dataset stats"):
        builder.generate_dataset_stats(1)
    assert path.read_text() == original


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_divisor_uses_global_population_across_chunks(device, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr(builder, "BATCH_SIZE", 1)
    # Unequal chunk means and a partial final chunk exercise global variance.
    values = np.concatenate((np.zeros(100), np.linspace(-3, 9, 137)))
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    divisor = builder._divisor(tensor)
    assert np.arcsinh(values / divisor).std() == pytest.approx(1, abs=1e-12)
    with pytest.raises(ValueError, match="no spatial variation"):
        builder._divisor(torch.zeros_like(tensor))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_patch_mean_pdf_matches_numpy_calculation(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    means = np.random.default_rng(42).normal(size=200)
    bandwidth = max(means.std() * len(means) ** -0.2, 1e-6)
    edges = np.linspace(means.min() - 4 * bandwidth, means.max() + 4 * bandwidth, 4097)
    step = edges[1] - edges[0]
    counts, _ = np.histogram(means, edges)
    radius = min(4095, max(1, int(np.ceil(4 * bandwidth / step))))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) * step / bandwidth) ** 2)
    kernel /= kernel.sum()
    density = np.convolve(counts / (len(means) * step), kernel, mode="full")[radius:radius + 4096]
    density /= density.sum() * step
    expected = np.stack(((edges[:-1] + edges[1:]) / 2, density)).astype(np.float32)
    actual = builder._pdf(torch.tensor(means, device=device, dtype=torch.float64))
    assert actual.device.type == "cpu"
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6, atol=1e-7)
