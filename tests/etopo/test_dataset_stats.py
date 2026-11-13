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


@pytest.mark.parametrize("z", [11, 12, 20])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("sample_count", [5, 7])
def test_generated_calibration_uses_actual_references_and_parents(z, device, sample_count, tmp_path, monkeypatch):
    from dataclasses import asdict
    import terrain_higan.dataset_stats as storage
    import torch.nn.functional as F

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    normalization = load_elevation_normalization()
    z0_stats = asdict(storage.TERRAIN_STATS[0])
    monkeypatch.setattr(builder, "DEFAULT_STATS_DIR", tmp_path / "stats")
    monkeypatch.setattr(storage, "DEFAULT_STATS_DIR", tmp_path / "stats")
    z0_path = tmp_path / "stats/z0/stats.json"
    z0_path.parent.mkdir(parents=True)
    z0_path.write_text(json.dumps({"format_version": 3, "stats": z0_stats}))
    monkeypatch.setattr(builder, "CALIBRATION_PATCHES", sample_count)
    monkeypatch.setattr(builder, "BATCH_SIZE", 3)
    rng = np.random.default_rng(23)
    parents = torch.tensor(rng.normal(0.2, 0.03, (sample_count, 1, 5, 5)), dtype=torch.float32, device=device)
    residual = torch.tensor(rng.normal(0, 0.01, (sample_count, 1, 10, 10)), dtype=torch.float32, device=device)
    residual -= residual.mean((-2, -1), keepdim=True)
    targets = F.interpolate(parents, scale_factor=2, mode="nearest") + residual
    calls = []

    def references(config, **kwargs):
        calls.append((config, kwargs))
        yield from zip(targets.split(3), parents.split(3))

    def unexpected_shards(*args, **kwargs):
        raise AssertionError("Generated calibration must not read physical shards or DCT shifts")

    monkeypatch.setattr(builder, "calibrate_reference_patch_scale", lambda *args, **kwargs: 2.)
    monkeypatch.setattr(builder, "reference_patch_batches", references)
    monkeypatch.setattr(builder, "_discover_shards", unexpected_shards)
    monkeypatch.setattr(builder, "compute_dct_shift", unexpected_shards)
    checkpoint = tmp_path / "generator.pt"
    builder.generate_dataset_stats(z, device=device, maps_dir=tmp_path / "maps",
                                   scale_invariant_upscaler_path=checkpoint)
    config, kwargs = calls[0]
    assert len(calls) == 1
    assert kwargs == dict(sample_count=sample_count, device=torch.device(device), seed=builder.SAMPLE_SEED, patch_scale=2.)
    predecessor = "z10" if z == 11 else f"z{z - 1}s"
    assert config.input_map_source_dir == tmp_path / "maps" / predecessor
    stats = storage.load_dataset_stats(z)
    raw = targets.double() * normalization.std_m + normalization.mean_m
    deviations = targets.double() - targets.double().mean((-2, -1), keepdim=True)
    residuals = targets.double() - F.interpolate(parents.double(), scale_factor=2, mode="nearest")
    assert not torch.allclose(residuals, targets.double() - F.interpolate(F.avg_pool2d(targets.double(), 2), scale_factor=2))
    assert stats.dataset_sample_count == sample_count
    assert stats.elevation_mean_m == pytest.approx(raw.mean().item())
    assert stats.elevation_std_m == pytest.approx(raw.std(correction=0).item())
    assert stats.dataset_minimum_value == pytest.approx(targets.min().item())
    assert stats.dataset_maximum_value == pytest.approx(targets.max().item())
    assert stats.dataset_minimum_raw_residual == pytest.approx(residuals.min().item())
    assert stats.dataset_maximum_raw_residual == pytest.approx(residuals.max().item())
    assert stats.dataset_minimum_patch_deviation == pytest.approx(deviations.min().item())
    assert stats.dataset_maximum_patch_deviation == pytest.approx(deviations.max().item())
    assert torch.asinh(residuals / stats.residual_divisor).std(correction=0).item() == pytest.approx(1)
    assert torch.asinh(deviations / stats.patch_deviation_divisor).std(correction=0).item() == pytest.approx(1)
    pdf = torch.load(tmp_path / f"stats/z{z}/patch_mean_pdf.pt", weights_only=True)
    torch.testing.assert_close(pdf, builder._pdf(targets.double().mean((-2, -1)).flatten()))
    document = json.loads((tmp_path / f"stats/z{z}/stats.json").read_text())
    assert document["reference_source"] == "scale_invariant"
    assert document["source_z_level"] == z - 1
    assert document["scale_invariant_upscaler_path"] == str(checkpoint.resolve())
    assert document["input_map_source_dir"] == str(config.input_map_source_dir.resolve())
    assert document["reference_sampling"] == "mean_balanced_5x5"
    assert "SIU" in document["reference_normalization"]
    assert document["reference_z_level"] == z
    assert document["siu_patch_scale"] == 2.
    assert document["siu_asinh_divisor"] == 0.5
    assert document["siu_normalization"] == "asinh"
    assert document["residual_baseline"] == "nearest(selected 5x5 parent)"
    assert "input_maps_per_batch" not in document
    assert document["calibration_patch_count"] == sample_count
    assert "dct_log_magnitude_shift" not in document


@pytest.mark.parametrize("z", [11, 12, 20])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_generated_stats_bootstrap_from_predecessor_maps_without_target_stats(z, device, tmp_path, monkeypatch):
    from dataclasses import asdict
    import terrain_higan.dataset_stats as storage
    from terrain_higan.projects.scale_invariant_upscaler.models import ScaleInvariantUpscaler
    from terrain_higan.projects.scale_invariant_upscaler.export import save_generator_checkpoint
    from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
    from terrain_higan.projects.zn_map_upscaler.reference_patches import load_reference_upscaler

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    normalization = load_elevation_normalization()
    z0_stats = asdict(storage.TERRAIN_STATS[0])
    root = tmp_path / "stats"
    monkeypatch.setattr(storage, "DEFAULT_STATS_DIR", root)
    monkeypatch.setattr(builder, "DEFAULT_STATS_DIR", root)
    monkeypatch.setattr(builder, "CALIBRATION_PATCHES", 7)
    monkeypatch.setattr(builder, "BATCH_SIZE", 3)
    storage.load_dataset_stats.cache_clear()
    z0_path = root / "z0" / "stats.json"
    z0_path.parent.mkdir(parents=True)
    z0_path.write_text(json.dumps({"format_version": 3, "stats": z0_stats}))
    config = ZnUpscalerConfig(z_level=z, maps_dir=tmp_path / "maps", analysis_dir=root,
                             scale_invariant_upscaler_path=tmp_path / "generator.pt")
    config.input_map_source_dir.mkdir(parents=True)
    maps = np.random.default_rng(42).normal(0.2, 0.03, (4, 1, 8, 8)).astype(np.float32)
    np.save(config.input_map_source_dir / "maps_000000.npy", maps)
    save_generator_checkpoint(ScaleInvariantUpscaler(), config.scale_invariant_upscaler_path,
                              normalization=asdict(normalization))
    target_stats = root / f"z{z}" / "stats.json"
    assert not target_stats.exists() and not config.siu_input_scale_path.exists()

    builder.generate_dataset_stats(z, device=device, maps_dir=config.maps_dir,
                                   scale_invariant_upscaler_path=config.scale_invariant_upscaler_path)

    calibration = json.loads(config.siu_input_scale_path.read_text())
    document = json.loads(target_stats.read_text())
    assert calibration["calibration_patch_count"] == 7
    assert calibration["siu_patch_scale"] == document["siu_patch_scale"]
    assert document["stats"]["residual_divisor"] > 0
    assert document["stats"]["patch_deviation_divisor"] > 0
    # SIU can still load and run after the output-derived stats are removed.
    target_stats.unlink()
    generator = load_reference_upscaler(config, device=device)
    parents = torch.from_numpy(maps[:2, :, :5, :5]).to(device)
    noise = torch.zeros(2, *generator.noise_shape, device=device)
    with torch.inference_mode():
        result = generator(parents, noise, torch.full((2,), z, device=device))
    torch.testing.assert_close(torch.nn.functional.avg_pool2d(result, 2), parents)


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
