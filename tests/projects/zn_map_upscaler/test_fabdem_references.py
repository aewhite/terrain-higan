from dataclasses import asdict
import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.nn import functional as F

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.projects.stochastic_patch_refiner.export import save_generator
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner
from terrain_higan.projects.zn_map_upscaler import train
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.fabdem_references import match_fabdem_bands
from terrain_higan.training.patch_calibration import bilinear_cardinal_steps, load_patch_calibration


DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]


@pytest.mark.parametrize("device", DEVICES)
def test_fabdem_matches_use_available_candidates_once(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parents = torch.tensor([2, -3, 2, 1, 2, -3, 3], device=device)
    candidates = torch.tensor([1, 2, 4, 2, -3, 1], device=device)
    matches = match_fabdem_bands(parents, candidates)
    matched = matches >= 0
    assert matches[matched].unique().numel() == 4
    torch.testing.assert_close(candidates[matches[matched]], parents[matched])
    assert [int((matched & (parents == band)).sum()) for band in (-3, 1, 2, 3)] == [1, 1, 2, 0]
    assert (match_fabdem_bands(parents, candidates[:0]) == -1).all()
    assert (match_fabdem_bands(parents, candidates + 20) == -1).all()
    assert (match_fabdem_bands(parents, parents) >= 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_training_calibrates_and_trains_with_mixed_fabdem_references(tmp_path, monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = ZnUpscalerConfig(
        z_level=11, device=device, model_dir=tmp_path / "models" / "zn_map_upscaler",
        maps_dir=tmp_path / "maps", analysis_dir=tmp_path / "stats", fabdem_base_dir=tmp_path / "fabdem",
        num_steps=1, minimum_steps=0, input_maps_per_batch=8, input_map_total_samples=8, patches_per_batch=8,
        model_layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", log_every_steps=1,
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    normalization = load_elevation_normalization()
    save_generator(PatchRefiner(10), config.refiner_path, normalization=asdict(normalization))

    axis = torch.arange(20, dtype=torch.float32) - 9.5
    base = (axis[:, None] + 2 * axis) / 2
    parent_means = torch.tensor([-3000., -2000., -1000., -400., 300., 400., 500., 600.])
    maps = normalize_elevation(parent_means[:, None, None, None] + base)
    config.input_map_source_dir.mkdir(parents=True)
    np.save(config.input_map_source_dir / "maps_000000.npy", maps.numpy())
    candidate_means = torch.tensor([300., 400., 500., 600., 800., 900., 1000., 1100.])
    detail = torch.tensor([[5., -5.], [-5., 5.]]).repeat(5, 5)
    raw = candidate_means[:, None, None, None] + detail
    candidates = normalize_elevation(raw)
    shard = config.fabdem_base_dir / "z11" / "10x10" / "shard-0000"
    shard.parent.mkdir(parents=True)
    raw.numpy().tofile(shard)

    # CPU tests use the same normalized shard content without the CUDA-only prefetch stage.
    if device == "cpu":
        class CpuLoader:
            def __init__(self, *, base_dir, **kwargs):
                assert base_dir == config.fabdem_base_dir

            def run(self, context):
                context.step_data.candidate_patches = candidates

        monkeypatch.setattr(train, "PatchLoaderStage", CpuLoader)

    batches = []
    actual_stage = train.ZnUpscalerTrainStage

    class RecordingStage(actual_stage):
        def run(self, context):
            super().run(context)
            batches.append(context.step_data)

    monkeypatch.setattr(train, "ZnUpscalerTrainStage", RecordingStage)
    monkeypatch.setattr(train, "DEFAULT_SAMPLE_SIZE", 11)
    monkeypatch.setattr(train, "_probe_model_save", Mock())
    monkeypatch.setattr(train, "ZnUpscalerLargeMapPreviewStage", Mock())
    monkeypatch.setattr(train, "save_zn_map_upscaler", Mock(return_value=(config.model_path, config.pt2_path, config.onnx_path)))
    train._train_and_save(config)

    data, = batches
    parents = data.reference_input_patches.cpu()
    matched = data.fabdem_matched.cpu()
    targets = data.real_patches.cpu()
    assert matched.sum().item() == 4
    assert all((candidates == target).flatten(1).all(1).any() for target in targets[matched])
    torch.testing.assert_close(F.avg_pool2d(targets[~matched], 2), parents[~matched])
    rows, columns = data.output_patch_offsets
    for parent, source, row, column in zip(parents, data.input_metric_patches.cpu(), rows.cpu(), columns.cpu()):
        torch.testing.assert_close(parent, source[..., row // 2:row // 2 + 5, column // 2:column // 2 + 5])
    assert data.critic_interpolation_loss.item() == 0

    calibration = load_patch_calibration(11, stats_dir=config.analysis_dir)
    assert calibration.range_patch_count == 11
    dx, dy = bilinear_cardinal_steps(parents.double())
    edges = torch.cat((dx.flatten(), dy.flatten()))
    assert (edges / calibration.cardinal_difference_asinh_divisor).asinh().square().mean().sqrt().item() == pytest.approx(1, rel=0.001)
    settings = json.loads((config.model_run_dir / "training_config.json").read_text())
    assert settings["reference_source"] == "fabdem_mixed"
    assert settings["refiner_path"] == str(config.refiner_path)
    report = config.analysis_dir / "z11" / "fabdem_coverage" / config.run_dir.name
    assert settings["fabdem_coverage_path"] == str(report / "coverage.json")
    coverage = json.loads((report / "coverage.json").read_text())
    assert sum(coverage["fabdem_matches"]) + sum(coverage["refiner_fallbacks"]) == 11
    assert sum(coverage["fabdem_candidates"]) == 16
    assert sum(coverage["z10_uniform_parents"]) == len(maps)
    assert not (config.run_dir / "fabdem_coverage").exists()
    assert (report / "coverage.png").is_file()
    parent_pdf = torch.load(report / "z10_uniform_parents_patch_mean_pdf.pt", weights_only=True)
    fabdem_pdf = torch.load(report / "fabdem_candidates_patch_mean_pdf.pt", weights_only=True)
    torch.testing.assert_close(parent_pdf[0], fabdem_pdf[0])
    events = EventAccumulator(str(config.run_dir)).Reload()
    assert events.Scalars("references/fabdem_fraction")[-1].value == 0.5
