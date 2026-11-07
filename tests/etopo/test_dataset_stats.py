"""Training calibration scans complete shards and preserves physical elevations."""
import json

import numpy as np
import pytest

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
        (path / "stats.json").write_text(json.dumps({"format_version": 2, "stats": asdict(stats)}))
    values = np.array([-100., 0., 200.])
    np.testing.assert_allclose(normalize_elevation(values), (values + 100) / 50)
    np.testing.assert_allclose(denormalize_elevation(normalize_elevation(values)), values)
    assert load_elevation_normalization().mean_m == z0.elevation_mean_m
    assert load_dataset_stats(1).elevation_mean_m == z1.elevation_mean_m
    storage.load_dataset_stats.cache_clear()


@pytest.mark.parametrize("z", [0, 1, 10, 11, 12, 20])
def test_level_calibration_matches_raw_population_and_residuals(z, tmp_path, monkeypatch):
    import torch
    import torch.nn.functional as F
    import terrain_higan.dataset_stats as storage
    from terrain_higan.constants import SYNTHETIC_STD_SCALES
    from terrain_higan.models.zn_training_constants import PATCH_SIZES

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
    source = target
    means = target.mean((2, 3), keepdims=True)
    if z > 10:
        target = means + (target - means) * SYNTHETIC_STD_SCALES[z - 11]
        if z > 11:
            source = means + (source - means) * SYNTHETIC_STD_SCALES[z - 12]
    parent = (source.mean((2, 3), keepdims=True) if z == 0 else
              F.avg_pool2d(torch.from_numpy(source), 2, 2).repeat_interleave(2, -1).repeat_interleave(2, -2).numpy())
    if z > 0:
        z0_path = root / "z0/3x3/shard-000"
        z0_path.parent.mkdir(parents=True)
        (np.arange(27, dtype=np.float32) * 7 - 50).tofile(z0_path)
        if z == 1:
            legacy = tmp_path / "stats/z0/stats.json"
            legacy.parent.mkdir(parents=True)
            legacy.write_text(json.dumps({"format_version": 1}))
    builder.generate_dataset_stats(z)
    normalization = load_elevation_normalization()
    assert (tmp_path / "stats/z0/stats.json").is_file()
    assert json.loads((tmp_path / "stats/z0/stats.json").read_text())["format_version"] == 2
    stats = storage.load_dataset_stats(z)
    assert stats.dataset_sample_count == len(raw)
    assert stats.elevation_mean_m == pytest.approx(target.mean())
    assert stats.elevation_std_m == pytest.approx(target.std())
    assert stats.dataset_minimum_raw_residual == pytest.approx((target - parent).min() / normalization.std_m)
    assert stats.dataset_maximum_raw_residual == pytest.approx((target - parent).max() / normalization.std_m)
    deviations = (target - target.mean((2, 3), keepdims=True)) / normalization.std_m
    residuals = (target - parent) / normalization.std_m
    assert np.arcsinh(deviations / stats.patch_deviation_divisor).std() == pytest.approx(1)
    assert np.arcsinh(residuals / stats.residual_divisor).std() == pytest.approx(1)
    pdf_path = tmp_path / f"stats/z{z}/patch_mean_pdf.pt"
    pdf = torch.load(pdf_path, weights_only=True)
    assert pdf.shape == (2, 4096)
    assert torch.isfinite(pdf).all() and (pdf[1] >= 0).all()
    grid_step = (pdf[0, -1] - pdf[0, 0]) / (pdf.shape[1] - 1)
    assert (pdf[1].sum() * grid_step).item() == pytest.approx(1, abs=1e-6)
    builder.generate_dataset_stats(z)
    torch.testing.assert_close(torch.load(pdf_path, weights_only=True), pdf, rtol=0, atol=0)
