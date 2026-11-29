import numpy as np
import pytest
import torch

from terrain_higan.projects.stochastic_patch_refiner.evaluate import evaluate_generator
from terrain_higan.projects.stochastic_patch_refiner.export import save_generator
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner


@pytest.mark.parametrize("z_level", [1, 10])
def test_held_out_evaluation_uses_saved_units_and_final_partial_batch(tmp_path, monkeypatch, z_level):
    model = PatchRefiner(z_level)
    size = model.patch_size
    checkpoint = tmp_path / "generator.pt"
    save_generator(model, checkpoint, normalization={"mean_m": 100., "std_m": 20.})
    shard_dir = tmp_path / "held_out" / f"z{z_level}/{size}x{size}"
    shard_dir.mkdir(parents=True)
    # Five nonflat targets with no within-parent detail, plus one flat target.
    parent = np.arange(model.parent_size**2, dtype=np.float32).reshape(1, 1, model.parent_size, model.parent_size)
    normalized = np.repeat(np.repeat(parent, 2, axis=-2), 2, axis=-1)
    real = np.tile(normalized * 20 + 100, (5, 1, 1, 1))
    np.concatenate((np.full((1, 1, size, size), 100., dtype=np.float32), real)).tofile(shard_dir / "shard-000.bin")

    def no_calibration():
        raise AssertionError("Evaluation must use artifact normalization")

    monkeypatch.setattr("terrain_higan.dataset_stats.load_elevation_normalization", no_calibration)
    report = evaluate_generator(checkpoint, tmp_path / "held_out", sample_count=20, batch_size=3)
    assert report["count"] == 5
    assert report["excluded_flat_count"] == 1
    assert report["parent_max_error"] < 1e-5
    assert report["diversity_rms"] > 0
    assert report["residual_rms"]["real"] == 0
    expected_slope = ((np.diff(normalized, axis=-1) ** 2).sum()
                      + (np.diff(normalized, axis=-2) ** 2).sum()) / (2 * size * (size - 1))
    assert report["slope_rms"]["real"] == pytest.approx(expected_slope ** 0.5)
    assert np.asarray(report["residual_dct_power"]["real"]).shape == (size, size)
    assert np.count_nonzero(report["residual_dct_power"]["real"]) == 0
    repeated = evaluate_generator(checkpoint, tmp_path / "held_out", sample_count=20, batch_size=3)
    assert repeated == report
    assert evaluate_generator(checkpoint, tmp_path / "held_out", sample_count=4, batch_size=3)["count"] == 4
    np.full((2, 1, size, size), 100., dtype=np.float32).tofile(shard_dir / "shard-000.bin")
    with pytest.raises(ValueError, match="no nonflat targets with nonflat parents"):
        evaluate_generator(checkpoint, tmp_path / "held_out")
