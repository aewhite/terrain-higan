import json
import sys

import numpy as np
import pytest
import torch

from terrain_higan.research import analyze_patches
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.models.patch_critic import CriticPatchFeatures
from terrain_higan.training import patch_calibration


def test_asinh_finds_an_interior_gain_for_an_asymmetric_population():
    values = torch.tensor([-999.001] * 4 + [1.] * 3996 + [1e-6] * 4000, dtype=torch.float64)
    fit = patch_calibration.fit_asinh([values])
    assert fit is not None
    assert fit.transform(values).std(correction=0).item() == pytest.approx(1, abs=1e-12)
    assert fit.peak == pytest.approx(5, abs=1e-6)


def test_asinh_approaches_linear_limit_when_the_target_is_unreachable_from_below():
    values = torch.tensor([-2., -1., 1., 2.], dtype=torch.float64)
    fit = patch_calibration.fit_asinh([values])
    assert fit is not None
    assert fit.stddev == pytest.approx(1)
    assert fit.peak == pytest.approx(2 / values.std(correction=0).item(), abs=1e-6)


def test_asinh_prefers_mild_gain_when_the_peak_is_independent_of_gain():
    values = torch.zeros(72, dtype=torch.float64)
    values[:2] = torch.tensor([-1., 1.])
    fit = patch_calibration.fit_asinh([values])
    assert fit is not None
    assert fit.peak == pytest.approx(6)
    assert fit.vh < 10


def test_asinh_rejects_zero_and_fits_sparse_nonzero_populations():
    assert patch_calibration.fit_asinh([torch.zeros(3, 1, 4, 4)]) is None
    values = torch.zeros(256, dtype=torch.float64)
    values[:2] = torch.tensor([-1., 1.])
    fit = patch_calibration.fit_asinh([values])
    assert fit is not None
    assert fit.peak == pytest.approx(128 ** 0.5)


def test_calibration_command_preserves_sample_fits_and_scans_all_shards_for_ranges(tmp_path, monkeypatch):
    base_dir = tmp_path / "dataset"
    shard_dir = base_dir / "z1/4x4"
    shard_dir.mkdir(parents=True)
    patches = np.arange(5 * 16, dtype=np.float32).reshape(5, 4, 4)
    patches[0] = 100
    patches.tofile(shard_dir / "shard-0000")
    tail = np.stack((
        np.linspace(-8000, 8000, 16, dtype=np.float32).reshape(4, 4),
        np.tile(np.array([[500., -500.], [-500., 500.]], dtype=np.float32), (2, 2)),
    ))
    tail.tofile(shard_dir / "shard-0001")
    stats_dir = tmp_path / "stats"
    level_dir = stats_dir / "z1"
    level_dir.mkdir(parents=True)
    existing_stats = level_dir / "stats.json"
    existing_stats.write_text("existing stats")
    calibration_path = level_dir / "calibration.json"
    monkeypatch.setattr(patch_calibration, "COMPONENT_CHUNK_VALUES", 2 * 16)
    monkeypatch.setattr(analyze_patches, "write_analysis_report", lambda *_: None)
    results = analyze_patches.analyze_patches(
        base_dir=base_dir, output_dir=tmp_path / "analysis", device="cpu", sample_size=3, batch_size=2,
    )
    assert not calibration_path.exists()

    monkeypatch.setattr(sys, "argv", [
        "patch_calibration", "1", "--base-dir", str(base_dir), "--stats-dir", str(stats_dir),
        "--device", "cpu", "--sample-size", "3", "--batch-size", "2",
    ])
    patch_calibration.main()
    assert existing_stats.read_text() == "existing stats"
    document = json.loads(calibration_path.read_text())
    assert document["format_version"] == 4
    assert set(document) == {
        "format_version", "z_level", "patch_size", "sample_count", "batch_size", "noise_std_m", "noise_seed",
        "residual_asinh_fit", "range_patch_count", "ranges", "residual_geometric_mean",
        "cardinal_difference_asinh_divisor", "critic_difference_asinh_divisor",
    }
    assert set(document["ranges"]) == {"elevation", "residual"}
    calibration = patch_calibration.load_patch_calibration(1, stats_dir=stats_dir)
    assert calibration.patch_size == 4
    assert calibration.sample_count == 3
    assert calibration.range_patch_count == 7
    assert calibration.batch_size == 2
    assert calibration.noise_std_m == 0.001
    assert calibration.noise_seed == patch_calibration.NOISE_SEED + 1
    components = results.levels[0].sample.components
    assert calibration.residual_asinh_fit == components.residual.fit

    generator = torch.Generator().manual_seed(calibration.noise_seed)
    noisy = []
    for shard in (patches, tail):
        for batch in torch.from_numpy(shard).reshape(-1, 1, 4, 4).double().split(2):
            noise = torch.randn(batch.shape, dtype=torch.float64, generator=generator)
            noisy.append(batch + 0.001 * noise)
    elevation = normalize_elevation(torch.cat(noisy))
    pooled = elevation.reshape(-1, 1, 2, 2, 2, 2).mean(dim=(3, 5))
    residual = elevation - pooled.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    for name, values in (("elevation", elevation), ("residual", residual)):
        bounds = getattr(calibration.ranges, name)
        assert bounds.minimum == pytest.approx(values.min().item())
        assert bounds.maximum == pytest.approx(values.max().item())

    magnitudes = residual.abs()
    expected_geometric_mean = magnitudes[magnitudes > 0].log().mean().exp().item()
    assert calibration.residual_geometric_mean == pytest.approx(expected_geometric_mean)

    steps = torch.cat((pooled.diff(dim=-1).flatten(), pooled.diff(dim=-2).flatten())).abs()
    nonzero_steps = steps[steps > 0]
    expected_log_step = nonzero_steps.log().mean().item()
    sin_cos = results.levels[0].sin_cos
    assert sin_cos.nonzero_step_count == nonzero_steps.numel()
    assert sin_cos.log_pixel_step == pytest.approx(expected_log_step)
    assert sin_cos.high_frequency == pytest.approx(0.25 * np.exp(-expected_log_step))

    clean = torch.from_numpy(patches[:calibration.sample_count]).double().reshape(-1, 1, 4, 4)
    parent = normalize_elevation(clean.reshape(-1, 1, 2, 2, 2, 2).mean(dim=(3, 5)))
    fine = torch.nn.functional.interpolate(parent, scale_factor=2, mode="bilinear", align_corners=False)
    # A 2×2 parent yields four undirected edges after the one-pixel calibration trim.
    tl, tr, bl, br = fine[..., 1:-1, 1:-1].flatten(1).unbind(1)
    steps = torch.stack((tr - tl, br - bl, bl - tl, br - tr))
    signed = torch.cat((steps.flatten(), -steps.flatten()))
    asinh_divisor = calibration.cardinal_difference_asinh_divisor
    transformed = (signed / asinh_divisor).asinh()
    assert transformed.mean().item() == pytest.approx(0)
    assert transformed.std(correction=0).item() == pytest.approx(1)
    assert asinh_divisor == results.levels[0].cardinal_differences.asinh.divisor
    critic_features = CriticPatchFeatures(calibration.critic_difference_asinh_divisor).double()(
        normalize_elevation(clean)
    )
    assert critic_features[:, 1:].std(correction=0).item() == pytest.approx(1)
    assert calibration.critic_difference_asinh_divisor != pytest.approx(asinh_divisor)

    del document["critic_difference_asinh_divisor"]
    calibration_path.write_text(json.dumps(document))
    with pytest.raises(TypeError, match="critic_difference_asinh_divisor"):
        patch_calibration.load_patch_calibration(1, stats_dir=stats_dir)


def test_calibration_requires_nonzero_parent_differences(tmp_path):
    patches = torch.tensor([[-1., 1.], [1., -1.]]).repeat(2, 2).reshape(1, 1, 4, 4)
    with pytest.raises(ValueError, match="No nonzero parent-grid differences"):
        patch_calibration.generate_patch_calibration(
            1, stats_dir=tmp_path, device="cpu", normalized_batches=[patches],
        )
    assert not (tmp_path / "z1/calibration.json").exists()


def test_calibration_requires_a_residual_fit_in_the_retained_sample(tmp_path):
    pooled = torch.arange(4, dtype=torch.float64).reshape(1, 1, 2, 2)
    first = pooled.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    tail = first + torch.tensor([[-1., 1.], [1., -1.]]).repeat(2, 2)
    with pytest.raises(ValueError, match="Missing residual asinh fit"):
        patch_calibration.generate_patch_calibration(
            1, stats_dir=tmp_path, device="cpu", sample_size=1, normalized_batches=[first, tail],
        )
    assert not (tmp_path / "z1/calibration.json").exists()


def test_load_rejects_an_unsupported_calibration_format(tmp_path):
    level_dir = tmp_path / "z1"
    level_dir.mkdir()
    (level_dir / "calibration.json").write_text('{"format_version": 3, "z_level": 1}')
    with pytest.raises(ValueError, match="Unexpected calibration format"):
        patch_calibration.load_patch_calibration(1, stats_dir=tmp_path)
