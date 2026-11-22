from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from terrain_higan.projects.high_zoom_patch_generator.config import HighZoomConfig
from terrain_higan.projects.high_zoom_patch_generator.data import calibrate_predecessor, PredecessorStage, source_provenance
from terrain_higan.projects.high_zoom_patch_generator.stages import StepData
from terrain_higan.training.training_loop import TrainingContext


def test_real_crop_calibration_and_mean_context_selection(tmp_path):
    rng = np.random.default_rng(3)
    maps = rng.normal(size=(20, 1, 12, 12)).astype(np.float32) * 0.1
    maps += np.linspace(-1, 1, 20, dtype=np.float32)[:, None, None, None]
    maps[0] = 0.25
    np.save(tmp_path / "maps_000000.npy", maps)
    config = HighZoomConfig(predecessor_dir=tmp_path, source_map_size=12,
                           calibration_samples=40, candidates_per_batch=20, patches_per_batch=20)
    norm = dict(mean_m=0., std_m=1.)
    before = torch.get_rng_state().clone()
    calibration = calibrate_predecessor(config, norm, "cpu")
    assert torch.equal(before, torch.get_rng_state())
    assert calibration["divisor"] > 0 and calibration["sample_count"] == 40
    assert calibration["predecessor"]["legacy_units_assumed"]
    repeated = calibrate_predecessor(config, norm, "cpu")
    torch.testing.assert_close(calibration["mean_pdf"], repeated["mean_pdf"], rtol=0, atol=0)
    data = StepData()
    PredecessorStage(config, calibration["mean_pdf"], "cpu").run(TrainingContext(1, data))
    assert data.real_coarse.shape == (20, 1, 5, 5)
    assert (data.real_coarse.std((1, 2, 3), correction=0) == 0).sum() == 1
    torch.testing.assert_close(data.mean_context, data.real_coarse.mean((2, 3)))
    (tmp_path / "metadata.json").write_text(json.dumps(dict(z_level=10, elevation_normalization=norm)))
    assert source_provenance(config, norm)["metadata"] is not None
    with pytest.raises(ValueError, match="normalization differs"):
        source_provenance(config, dict(mean_m=1., std_m=1.))
    with pytest.raises(ValueError, match="wrong z_level"):
        source_provenance(replace(config, z_level=12), norm)


def test_entirely_flat_calibration_fails_but_flat_training_crops_are_valid(tmp_path):
    np.save(tmp_path / "maps_000000.npy", np.ones((3, 1, 8, 8), dtype=np.float32))
    config = HighZoomConfig(predecessor_dir=tmp_path, source_map_size=8,
                           candidates_per_batch=4, patches_per_batch=2, calibration_samples=4)
    with pytest.raises(ValueError, match="no spatial variation"):
        calibrate_predecessor(config, dict(mean_m=0., std_m=1.), "cpu")
    stage = PredecessorStage(config, torch.tensor([[-1., 1.], [1., 1.]]), "cpu")
    data = StepData()
    stage.run(TrainingContext(1, data))
    torch.testing.assert_close(data.real_coarse, torch.ones(2, 1, 5, 5))
