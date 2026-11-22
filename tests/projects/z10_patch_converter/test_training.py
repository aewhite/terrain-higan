"""Optimization, self-contained checkpoints, and CUDA entry-point smoke tests."""
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch
from unittest.mock import Mock

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.z10_patch_converter.calculate_stats import fit_zoom_functions, measure_patches
from terrain_higan.projects.z10_patch_converter.checkpoints import load_converter, save_checkpoint
from terrain_higan.projects.z10_patch_converter.config import PatchConverterConfig
from terrain_higan.projects.z10_patch_converter.data import SAMPLING_POLICY
from terrain_higan.projects.z10_patch_converter.losses import DCTMeanLoss
from terrain_higan.projects.z10_patch_converter.models import PatchConverter
from terrain_higan.projects.z10_patch_converter.stages import StepData, TrainStage
from terrain_higan.projects.z10_patch_converter.train import train_converters, validate_stats
from terrain_higan.projects.z10_patch_converter import train
from terrain_higan.training.training_loop import TrainingContext


def calibration():
    patches = np.random.default_rng(12).normal(size=(4, 10, 10)) * 0.1
    levels = {9: measure_patches(patches), 10: measure_patches(patches * 0.7)}
    stats = fit_zoom_functions(levels)
    stats["elevation_normalization"] = asdict(load_elevation_normalization())
    stats["patch_mean_pdfs"] = {str(z): [[-10., 10.], [1., 1.]] for z in (9, 10)}
    stats["sampling"] = {"policy": SAMPLING_POLICY, "central_fraction": 0.95, "cap_stddevs": 5.0}
    return stats


def test_optimizer_step_and_checkpoint_round_trip_without_dataset_access(tmp_path):
    torch.manual_seed(7)
    stats = calibration()
    model = PatchConverter(2, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = DCTMeanLoss(np.full(99, -5), np.full(99, 1e-5))
    data = StepData()
    data.real_patches = torch.randn(2, 1, 10, 10) * 0.1
    before = model.finalizer[-1].bias.detach().clone()
    TrainStage(model, criterion, optimizer, 0.01).run(TrainingContext(1, data))
    assert not torch.equal(model.finalizer[-1].bias, before)
    assert all(torch.isfinite(value) for value in data.metrics.values())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model=model, optimizer=optimizer, stats=stats, config={},
                    target_zoom=11, step=1, device="cpu")
    loaded, metadata = load_converter(path)
    assert metadata["target_zoom"] == 11 and metadata["step"] == 1
    assert metadata["elevation_normalization"] == stats["elevation_normalization"]
    with torch.no_grad():
        torch.testing.assert_close(loaded(data.real_patches), model(data.real_patches)[0])
    payload = torch.load(path, weights_only=True)
    restored = PatchConverter(**payload["model_config"])
    restored.load_state_dict(payload["model"])
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-4)
    restored_optimizer.load_state_dict(payload["optimizer"])
    # A subsequent optimization step is identical after model/optimizer restoration.
    for current, current_optimizer in ((model, optimizer), (restored, restored_optimizer)):
        step_data = StepData()
        step_data.real_patches = data.real_patches
        TrainStage(current, criterion, current_optimizer, 0.01).run(TrainingContext(2, step_data))
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b)


def test_stats_validation_rejects_old_sampling_and_normalization():
    config = PatchConverterConfig(z_levels=(11,))
    stats = calibration()
    validate_stats(stats, config)
    stats["sampling"]["policy"] = "old_equal_bins"
    with pytest.raises(ValueError, match="recalculate"):
        validate_stats(stats, config)
    stats["sampling"]["policy"] = SAMPLING_POLICY
    stats["elevation_normalization"]["std_m"] *= 2
    with pytest.raises(ValueError, match="normalization differ"):
        validate_stats(stats, config)


def test_training_requires_explicit_available_cuda_device():
    with pytest.raises(ValueError, match="explicitly selected CUDA"):
        train_converters(PatchConverterConfig(device="cpu", z_levels=(11,)))


def test_startup_recalculates_existing_stats_unless_explicitly_disabled(tmp_path, monkeypatch):
    path = tmp_path / "stats.json"
    path.write_text('{"stale": true}')
    fresh = calibration()
    calculate = Mock(return_value=fresh)
    monkeypatch.setattr(train, "calculate_stats", calculate)
    assert train.prepare_stats(PatchConverterConfig(stats_path=path)) == fresh
    calculate.assert_called_once()
    assert json.loads(path.read_text()) == fresh
    calculate.reset_mock()
    assert train.prepare_stats(PatchConverterConfig(stats_path=path, recalculate_stats=False)) == fresh
    calculate.assert_not_called()


def test_cli_allows_explicit_stats_reuse_and_resume_keeps_checkpoint_calibration(tmp_path, monkeypatch):
    launch = Mock()
    monkeypatch.setattr(train, "train_converters", launch)
    train.main(["--no-recalculate-stats"])
    assert not launch.call_args.args[0].recalculate_stats
    train.main(["--z-levels", "11", "--resume", str(tmp_path / "checkpoint.pt")])
    assert launch.call_args.args[0].resume == tmp_path / "checkpoint.pt"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_training_and_resume_with_small_shards(tmp_path):
    directory = tmp_path / "z10" / "10x10"
    directory.mkdir(parents=True)
    patches = np.random.default_rng(8).normal(size=(16, 10, 10)).astype(np.float32) * 100
    patches.tofile(directory / "shard-000")
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(json.dumps(calibration()))
    options = dict(device="cuda:0", z_levels=(11,), num_steps=1, patches_per_batch=2,
                   candidates_per_batch=8, base_dir=tmp_path,
                   stats_path=stats_path, model_dir=tmp_path / "models", run_root=tmp_path / "runs",
                   log_every_steps=1, checkpoint_every_steps=1, image_every_steps=1,
                   run_name="test", recalculate_stats=False)
    checkpoint = train_converters(PatchConverterConfig(**options))[11]
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert payload["step"] == 1
    options.update(num_steps=2, resume=checkpoint)
    resumed = train_converters(PatchConverterConfig(**options))[11]
    assert resumed == checkpoint
    assert torch.load(resumed, weights_only=True, map_location="cpu")["step"] == 2


def test_training_clips_large_finite_gradients_and_reports_original_norm():
    torch.manual_seed(17)
    model = PatchConverter(2, 3)
    criterion = DCTMeanLoss(np.full(99, -10.), np.full(99, 1e-7))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    data = StepData()
    data.real_patches = torch.randn(2, 1, 10, 10) * 0.1
    limit = 1e-3
    TrainStage(model, criterion, optimizer, 0.01, max_grad_norm=limit).run(TrainingContext(1, data))
    assert data.metrics["gradient/norm_before_clipping"] > limit
    clipped = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm()
    assert clipped <= limit * 1.001
