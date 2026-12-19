"""Measured patch shards and training calibration."""
import json
from itertools import islice

import numpy as np
import pytest
import torch

from terrain_higan.dataset_stats import ElevationNormalization, load_dataset_stats, load_elevation_normalization
from terrain_higan.etopo import dataloader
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


def test_analysis_and_training_keep_their_shard_batch_boundaries(tmp_path, monkeypatch):
    directory = tmp_path / "z0/2x2"
    directory.mkdir(parents=True)
    paths = [directory / f"shard-{index:06d}" for index in range(3)]
    raw = np.arange(36, dtype=np.float32).reshape(9, 1, 2, 2)
    raw[3:].tofile(paths[2])
    paths[1].touch()
    raw[:3].tofile(paths[0])

    analysis = list(dataloader.iter_raw_patch_batches(paths, patch_size=2, batch_size=4))
    assert [len(batch) for batch in analysis] == [3, 4, 2]
    torch.testing.assert_close(torch.cat(analysis), torch.from_numpy(raw))

    monkeypatch.setattr(dataloader, "load_elevation_normalization", lambda: ElevationNormalization(2, 4))
    settings = dict(base_dir=tmp_path, z_level=0, patch_size=2, patches_per_batch=4)
    expected = (torch.from_numpy(raw).reshape(9, 4) - 2) / 4
    finite = dataloader.ETOPOShardIterableDataset(**settings, loop=False)
    assert len(finite) == 2
    torch.testing.assert_close(torch.stack(list(finite)), expected[:8].reshape(2, -1))

    looping = dataloader.ETOPOShardIterableDataset(**settings)
    batches = torch.stack(list(islice(looping, 3)))
    torch.testing.assert_close(batches, expected[torch.arange(12) % len(raw)].reshape(3, -1))


def test_training_rejects_a_patch_split_between_shards(tmp_path):
    directory = tmp_path / "z0/2x2"
    directory.mkdir(parents=True)
    for index in range(2):
        np.zeros(2, dtype=np.float32).tofile(directory / f"shard-{index:06d}")

    with pytest.raises(ValueError, match="partial patch.*shard-000000"):
        dataloader.ETOPOShardIterableDataset(tmp_path, z_level=0, patch_size=2, patches_per_batch=1)


def test_normalization_uses_z0_despite_different_level_moments(tmp_path, monkeypatch):
    from dataclasses import asdict, replace
    import terrain_higan.dataset_stats as storage
    from terrain_higan.etopo.normalization import normalize_elevation, denormalize_elevation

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


@pytest.mark.parametrize("z", [0, 1, 10])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("calibration_count", [5, 7])
def test_level_calibration_matches_raw_population_and_residuals(z, device, calibration_count, tmp_path, monkeypatch):
    import torch
    import torch.nn.functional as F
    import terrain_higan.dataset_stats as storage
    from terrain_higan.models.zn_training_constants import PATCH_SIZES

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr(builder, "CALIBRATION_PATCHES", calibration_count)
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
    parent = (target.mean((2, 3), keepdims=True) if z == 0 else
              F.interpolate(F.avg_pool2d(torch.from_numpy(target), 2, 2), scale_factor=2, mode="nearest").numpy())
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
    assert document["residual_baseline"] == ("patch_mean" if z == 0 else "nearest(pooled target)")
    assert document["calibration_patch_count"] == calibration_count
    pdf_path = tmp_path / f"stats/z{z}/patch_mean_pdf.pt"
    pdf = torch.load(pdf_path, weights_only=True)
    assert pdf.shape == (2, 4096)
    assert torch.isfinite(pdf).all() and (pdf[1] >= 0).all()
    grid_step = (pdf[0, -1] - pdf[0, 0]) / (pdf.shape[1] - 1)
    assert (pdf[1].sum() * grid_step).item() == pytest.approx(1, abs=1e-6)
    builder.generate_dataset_stats(z, device=device)
    torch.testing.assert_close(torch.load(pdf_path, weights_only=True), pdf, rtol=0, atol=0)


def test_dataset_stats_are_limited_to_etopo_levels():
    with pytest.raises(ValueError, match="available for z0–z10"):
        builder.generate_dataset_stats(11, device="cpu")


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
