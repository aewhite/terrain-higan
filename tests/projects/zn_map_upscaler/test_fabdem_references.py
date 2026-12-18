import json
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.nn import functional as F

from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.fabdem.process_fabdem import ElevationBandReservoir, MEAN_ELEVATION_BAND_M
from terrain_higan.projects.zn_map_upscaler import train
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.fabdem_references import (
    FabdemReferencePatchesStage, adjust_reference_patches, match_pooled_patches, measured_elevation_bounds,
)
from terrain_higan.projects.zn_map_upscaler.stages import ZnUpscalerStepData
from terrain_higan.training import TrainingContext
from terrain_higan.training.patch_calibration import bilinear_cardinal_steps, load_patch_calibration


DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]


@pytest.mark.parametrize("device", DEVICES)
def test_spatial_matching_keeps_distinct_candidates_and_maximum_coverage(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parents = torch.tensor([71., -75., 24., 174., 220., 23.], device=device)
    candidates = torch.tensor([25., 0., 270., 124., -125.], device=device)
    parent_patches = parents[:, None, None, None].expand(-1, 1, 5, 5)
    candidate_patches = candidates[:, None, None, None].expand(-1, 1, 5, 5)
    matches = match_pooled_patches(parent_patches, candidate_patches, 50.0)
    matched = matches >= 0
    assert matched.sum() == matches[matched].unique().numel() == 5
    assert ((candidates[matches[matched]] - parents[matched]).abs() <= 50).all()
    assert (match_pooled_patches(parent_patches, candidate_patches[:0], 50) == -1).all()
    assert (match_pooled_patches(parent_patches, candidate_patches + 1000, 50) == -1).all()
    assert (match_pooled_patches(parent_patches, parent_patches, 50) >= 0).all()

    # The cheapest pair would consume the only option for the second parent.
    parent_patches = torch.tensor([0., 50.], device=device)[:, None, None, None].expand(-1, 1, 5, 5)
    candidate_patches = torch.tensor([5., -45.], device=device)[:, None, None, None].expand(-1, 1, 5, 5)
    assert match_pooled_patches(parent_patches, candidate_patches, 50).tolist() == [1, 0]


@pytest.mark.parametrize("device", DEVICES)
def test_spatial_match_scores_aligned_cells_and_the_scaled_etopo_shape(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    slope = torch.arange(-2., 3., device=device).repeat(5, 1) * 10
    parent = (40 + slope)[None, None]
    candidates = torch.stack((40 - slope, 40 + slope * 0.9, 85 + slope, 95 + slope))[:, None]
    assert match_pooled_patches(parent, candidates, 50).tolist() == [2]
    assert match_pooled_patches(parent, candidates[3:], 50).tolist() == [-1]

    candidates = torch.stack((85 + slope * 4, 40 + slope * 0.9))[:, None]
    assert match_pooled_patches(parent, candidates, 50).tolist() == [1]
    assert match_pooled_patches(parent, candidates, 50, scale_ranges=True).tolist() == [0]


@pytest.mark.parametrize("scale_ranges", [False, True])
def test_sampled_matching_favors_closer_shapes_within_the_elevation_limit(scale_ranges):
    slope = torch.arange(-2., 3.).repeat(5, 1) * 10
    parent = (40 + slope)[None, None]
    candidates = torch.stack((40 + slope, 40 + slope * 0.8, 40 + slope * 0.4, 100 + slope))[:, None]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        selected = [
            match_pooled_patches(parent, candidates, 50, scale_ranges=scale_ranges, temperature=5).item()
            for _ in range(256)
        ]
    best, second, third, ineligible = np.bincount(selected, minlength=len(candidates))
    assert best > second > third > 0
    assert ineligible == 0


@pytest.mark.parametrize("device", DEVICES)
def test_sampled_matching_keeps_distinct_fallbacks_beyond_the_shortlist(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent = torch.zeros((12, 1, 5, 5), device=device)
    candidates = torch.arange(12., device=device)[:, None, None, None].expand_as(parent)
    matches = match_pooled_patches(parent, candidates, 50, temperature=5)
    assert matches.sort().values.tolist() == list(range(12))


def test_reference_adjustment_matches_parent_mean_and_caps_pooled_range():
    pool_axis = torch.arange(-2., 3.).repeat(5, 1)
    detail = 200 * torch.tensor([[1., -1.], [-1., 1.]]).repeat(5, 5)
    pooled = 40 + torch.stack((pool_axis * 50, pool_axis, pool_axis * 0, pool_axis * 50))[:, None]
    patches = pooled.repeat_interleave(2, -1).repeat_interleave(2, -2) + detail
    parents = (95 + torch.stack((pool_axis * 5, pool_axis * 5, pool_axis * 5, pool_axis * 0)))[:, None]

    adjusted, scales = adjust_reference_patches(patches, F.avg_pool2d(patches, 2), parents)
    torch.testing.assert_close(scales, torch.tensor([0.1, 1, 1, 0]))
    torch.testing.assert_close(adjusted, 95 + (patches - 40) * torch.tensor([0.1, 1, 1, 0])[:, None, None, None])
    torch.testing.assert_close(adjusted.mean((2, 3)), parents.mean((2, 3)))


@pytest.mark.parametrize(("parent_m", "fabdem_m", "etopo_m", "matches"), [
    (-510, -490, -1000, (False, False)), (-490, -510, -1000, (False, False)),
    (110, 500, 90, (False, False)), (90, 500, 110, (False, False)),
    (300, 300, -1000, (True, False)), (-700, 300, -700, (False, True)),
])
def test_source_limits_and_empty_balanced_batches(parent_m, fabdem_m, etopo_m, matches):
    def flat(elevation, size):
        return normalize_elevation(torch.full((1, 1, size, size), float(elevation)))

    data = ZnUpscalerStepData()
    data.input_metric_patches = flat(parent_m, 6)
    data.input_map = flat(parent_m, 14)
    data.output_metric_rows = data.output_metric_columns = torch.zeros(1, dtype=torch.long)
    data.candidate_patches = flat(fabdem_m, 10)
    data.etopo_candidate_patches = flat(etopo_m, 10)
    stage = FabdemReferencePatchesStage(
        parent_size=5, patches_per_batch=2, tolerance_m=50, fabdem_min_mean_m=-500, etopo_max_mean_m=100,
    )
    stage.run(TrainingContext(1, data))
    assert (data.fabdem_matched.item(), data.etopo_matched.item()) == matches
    assert data.skip_training
    assert data.real_patches.shape == (0, 1, 10, 10)
    assert data.input_map.shape[0] == data.reference_input_patches.shape[0] == 0


def test_interpolation_rematches_generated_patches_and_adjusts_both_sources():
    means = torch.tensor([300., -700., 900.])[:, None, None, None]
    detail = torch.tensor([[5., -5.], [-5., 5.]]).repeat(5, 5)
    slope = torch.arange(-2., 3.).repeat_interleave(2).expand_as(detail)
    data = ZnUpscalerStepData()
    data.input_metric_patches = normalize_elevation(means.expand(-1, 1, 6, 6))
    data.input_map = normalize_elevation(means.expand(-1, 1, 14, 14))
    data.output_metric_rows = data.output_metric_columns = torch.zeros(3, dtype=torch.long)
    data.candidate_patches = normalize_elevation(torch.stack((300 - detail, 900 + detail))[:, None])
    data.etopo_candidate_patches = normalize_elevation((-720 + 4 * slope + detail)[None, None])
    stage = FabdemReferencePatchesStage(
        parent_size=5, patches_per_batch=4, tolerance_m=50, fabdem_min_mean_m=-500, etopo_max_mean_m=100,
        match_temperature_m=5,
    )
    stage.run(TrainingContext(1, data))
    assert len(data.real_patches) == 2
    assert data.fabdem_matched[data.reference_retained_slots].sum().item() == 1
    assert data.etopo_matched[data.reference_retained_slots].sum().item() == 1
    normal_targets = data.real_patches.clone()
    generated = normalize_elevation(
        torch.stack((torch.full_like(detail, 925), -705 + slope, 920 + slope))[:, None],
    ).requires_grad_()

    rng_state = torch.random.get_rng_state()
    slots, targets = stage.interpolation_targets(data, generated)

    # Both high queries want the same FABDEM record. The closer shape gets it.
    assert slots.tolist() == [0, 1]
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    torch.testing.assert_close(targets, normalize_elevation(
        torch.stack((925 + detail, -705 + slope + detail / 4))[:, None],
    ))
    torch.testing.assert_close(data.real_patches, normal_targets)
    assert not targets.requires_grad
    slots, targets = stage.interpolation_targets(data, generated + 10)
    assert len(slots) == len(targets) == 0


def test_coarser_fabdem_ranks_capped_shape_and_adjusts_both_lookups():
    axis = torch.arange(-2., 3.).expand(5, 5)
    slope = axis.repeat_interleave(2, 0).repeat_interleave(2, 1)
    detail = torch.tensor([[40., -40.], [-40., 40.]]).repeat(5, 5)
    data = ZnUpscalerStepData()
    parents = torch.stack((300 + 2 * axis, -700 + axis))[:, None]
    data.input_metric_patches = normalize_elevation(parents)
    data.input_map = normalize_elevation(F.pad(parents, (4, 4, 4, 4), mode="replicate"))
    data.output_metric_rows = data.output_metric_columns = torch.zeros(2, dtype=torch.long)
    data.candidate_patches = normalize_elevation(torch.stack((310 + 8 * slope + detail, 300 + 1.8 * slope))[:, None])
    data.etopo_candidate_patches = normalize_elevation((-710 + 4 * slope + detail)[None, None])
    stage = FabdemReferencePatchesStage(
        parent_size=5, patches_per_batch=2, tolerance_m=50, fabdem_min_mean_m=-500, etopo_max_mean_m=100,
        scale_fabdem_ranges=True,
    )
    stage.run(TrainingContext(1, data))
    expected = torch.stack((300 + 2 * slope + detail / 4, -700 + slope + detail / 4))[:, None]
    torch.testing.assert_close(data.real_patches, normalize_elevation(expected))
    torch.testing.assert_close(data.reference_range_scales, torch.full((2,), 0.25))

    generated = normalize_elevation(torch.stack((320 + 2 * slope, -695 + slope))[:, None])
    slots, targets = stage.interpolation_targets(data, generated)
    assert slots.tolist() == [0, 1]
    torch.testing.assert_close(targets, normalize_elevation(expected + torch.tensor([20, 5])[:, None, None, None]))
    for scales in data.interpolation_reference_range_scales:
        torch.testing.assert_close(scales, torch.tensor([0.25]))


def test_elevation_bounds_require_current_fabdem_metadata(tmp_path):
    config = ZnUpscalerConfig(z_level=13, fabdem_base_dir=tmp_path / "fabdem", base_dir=tmp_path / "etopo")
    fabdem = config.fabdem_base_dir / "z13/10x10"
    fabdem.mkdir(parents=True)
    np.full((1, 100), 1000, dtype=np.float32).tofile(fabdem / "shard-0000")
    with pytest.raises(FileNotFoundError, match=r"z13/10x10/sampling\.json"):
        measured_elevation_bounds(config)

    (fabdem / "sampling.json").write_text(json.dumps({"mean_elevation_band_m": 100}))
    with pytest.raises(KeyError, match="candidate_elevation_extrema_m"):
        measured_elevation_bounds(config)


@pytest.mark.parametrize(("mean_limit", "expected_max"), [(-500, 9500), (-450, 9100)])
@pytest.mark.parametrize("z_level", [14, 20])
def test_elevation_bounds_use_metadata_and_scan_partial_band_and_etopo(tmp_path, mean_limit, expected_max, z_level):
    config = ZnUpscalerConfig(z_level=z_level, fabdem_base_dir=tmp_path / "fabdem",
                              base_dir=tmp_path / "etopo", fabdem_min_mean_m=mean_limit)
    fabdem = config.fabdem_base_dir / "z14/10x10"
    etopo = config.base_dir / "z10/10x10"
    for source in (fabdem, etopo):
        source.mkdir(parents=True)

    retained = np.stack((
        np.full(100, -525, dtype=np.float32),
        np.full(100, -580, dtype=np.float32),
    ))
    retained[:, 0] = [9100, 9400]
    retained.tofile(fabdem / "shard-0000")
    etopo_patches = np.stack((np.full(100, 300, dtype=np.float32), np.full(100, -4000, dtype=np.float32)))
    etopo_patches[:, 0] = [-11_000, -10_800]
    for index, patch in enumerate(etopo_patches):
        patch.tofile(etopo / f"shard-{index:04d}")
    (fabdem / "sampling.json").write_text(json.dumps({
        "mean_elevation_band_m": 100,
        "candidate_elevation_extrema_m": {
            "-600": [-11_000, 9600], "-500": [-700, 9500], "8000": [7500, 8735],
        },
    }))

    bounds = measured_elevation_bounds(config)
    assert bounds.minimum == pytest.approx(normalize_elevation(-10_800))
    assert bounds.maximum == pytest.approx(normalize_elevation(expected_max))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("z_level", "fabdem_zoom"), [(11, 11), (15, 14)])
def test_training_calibrates_and_trains_with_mixed_measured_references(tmp_path, monkeypatch, device, z_level, fabdem_zoom):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = ZnUpscalerConfig(
        z_level=z_level, device=device, model_dir=tmp_path / "models" / "zn_map_upscaler",
        maps_dir=tmp_path / "maps", analysis_dir=tmp_path / "stats",
        fabdem_base_dir=tmp_path / "fabdem", base_dir=tmp_path / "etopo",
        num_steps=3, minimum_steps=0, input_maps_per_batch=8, input_map_total_samples=16, patches_per_batch=6,
        model_layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", log_every_steps=1, image_every_steps=1,
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    load_refiner = Mock(side_effect=AssertionError("Measured references require no refiner"))
    monkeypatch.setattr(train, "load_configured_refiner", load_refiner)

    axis = torch.arange(20, dtype=torch.float32) - 9.5
    base = (axis[:, None] + 2 * axis) / 2
    parent_means = torch.tensor([-1000., -490., -400., 70., 140., 300., 600., -510.])
    maps = normalize_elevation(parent_means[:, None, None, None] + base)
    config.input_map_source_dir.mkdir(parents=True)
    np.save(config.input_map_source_dir / "maps_000000.npy", maps.numpy())
    np.save(config.input_map_source_dir / "maps_000001.npy", normalize_elevation(4000 + base).expand_as(maps).numpy())
    if z_level == 15:
        baseline_dir = config.maps_dir / "z10"
        baseline_dir.mkdir()
        for path in config.input_map_source_dir.glob("*.npy"):
            (baseline_dir / path.name).symlink_to(path)
    candidate_means = torch.tensor([300., 70., -400., -525., 140., 900., 1000., 1100.])
    detail = torch.tensor([[5., -5.], [-5., 5.]]).repeat(5, 5)
    source_axis = torch.linspace(-40, 40, 5).repeat_interleave(2)
    raw = candidate_means[:, None, None, None] + detail
    if z_level == 15:
        raw = raw + source_axis
    candidates = normalize_elevation(raw)
    shard = config.fabdem_base_dir / f"z{fabdem_zoom}" / "10x10" / "shard-0000"
    shard.parent.mkdir(parents=True)
    raw.numpy().tofile(shard)
    reservoir = ElevationBandReservoir(len(raw), config.patch_size, np.random.default_rng(0))
    reservoir.add(raw.flatten(1).numpy())
    shard.with_name("sampling.json").write_text(json.dumps({
        "mean_elevation_band_m": MEAN_ELEVATION_BAND_M,
        "candidate_elevation_extrema_m": reservoir.extrema,
    }))
    etopo_means = torch.tensor([-990., -490., -515., 90., 110., -10800.])
    etopo_raw = etopo_means[:, None, None, None] + source_axis + detail
    etopo_shard = config.base_dir / "z10" / "10x10" / "shard-0000"
    etopo_shard.parent.mkdir(parents=True)
    etopo_raw.numpy().tofile(etopo_shard)

    # CPU tests use the same normalized shard content without the CUDA-only prefetch stage.
    if device == "cpu":
        class CpuLoader:
            def __init__(self, *, base_dir, z_level, patches_per_batch, target_attr, **kwargs):
                self.target_attr = target_attr
                if base_dir == config.fabdem_base_dir:
                    assert z_level == fabdem_zoom and patches_per_batch == len(raw)
                    self.patches = candidates
                else:
                    assert base_dir == config.base_dir and z_level == 10 and patches_per_batch == len(etopo_raw)
                    self.patches = normalize_elevation(etopo_raw)

            def run(self, context):
                setattr(context.step_data, self.target_attr, self.patches)

        monkeypatch.setattr(train, "PatchLoaderStage", CpuLoader)

    batches = []
    actual_stage = train.ZnUpscalerTrainStage

    class RecordingStage(actual_stage):
        def run(self, context):
            super().run(context)
            batches.append(context.step_data)

    monkeypatch.setattr(train, "ZnUpscalerTrainStage", RecordingStage)
    monkeypatch.setattr(train, "DEFAULT_SAMPLE_SIZE", 12)
    monkeypatch.setattr(train, "_probe_model_save", Mock())
    monkeypatch.setattr(train, "ZnUpscalerLargeMapPreviewStage", Mock())
    monkeypatch.setattr(train, "save_zn_map_upscaler", Mock(return_value=(config.model_path, config.pt2_path, config.onnx_path)))
    train._train_and_save(config)

    data, empty, resumed = batches
    assert empty.skip_training and not hasattr(empty, "generator_loss")
    assert resumed.generated_patches.shape == data.generated_patches.shape
    parents = data.reference_input_patches.cpu()
    fabdem, etopo = data.fabdem_matched.cpu(), data.etopo_matched.cpu()
    retained = data.reference_retained_slots.cpu()
    targets = data.real_patches.cpu()
    assert fabdem.sum().item() == 4 and etopo.sum().item() == 3
    assert fabdem[retained].sum() == etopo[retained].sum() == 3
    assert len(targets) == len(data.generated_patches) == config.patches_per_batch
    load_refiner.assert_not_called()
    torch.testing.assert_close(data.reference_parent_means_m.cpu()[~(fabdem | etopo)],
                               torch.tensor([600.]), atol=10, rtol=0)
    torch.testing.assert_close(parents.mean(dim=(1, 2, 3)),
                               normalize_elevation(data.reference_parent_means_m.cpu()[retained]))
    if z_level == 11:
        assert all((candidates == target).flatten(1).all(1).any() for target in targets[fabdem[retained]])
    else:
        pooled_fabdem = F.avg_pool2d(targets[fabdem[retained]], 2).flatten(1)
        fabdem_parents = parents[fabdem[retained]].flatten(1)
        torch.testing.assert_close(pooled_fabdem.mean(dim=1), fabdem_parents.mean(dim=1))
        torch.testing.assert_close(pooled_fabdem.amax(dim=1) - pooled_fabdem.amin(dim=1),
                                   fabdem_parents.amax(dim=1) - fabdem_parents.amin(dim=1))
    pooled_etopo = F.avg_pool2d(targets[etopo[retained]], 2).flatten(1)
    etopo_parents = parents[etopo[retained]].flatten(1)
    torch.testing.assert_close(pooled_etopo.amax(dim=1) - pooled_etopo.amin(dim=1),
                               etopo_parents.amax(dim=1) - etopo_parents.amin(dim=1))
    torch.testing.assert_close(pooled_etopo.mean(dim=1), etopo_parents.mean(dim=1), atol=1e-6, rtol=0)
    rows, columns = data.output_patch_offsets
    for parent, source, row, column in zip(parents, data.input_metric_patches.cpu(), rows.cpu(), columns.cpu()):
        torch.testing.assert_close(parent, source[..., row // 2:row // 2 + 5, column // 2:column // 2 + 5])
    changes = data.interpolation_score_changes
    assert 0 < changes.target.numel() <= len(data.generated_patches)
    assert empty.interpolation_score_changes is None
    torch.testing.assert_close(
        data.critic_loss,
        data.critic_adversarial_loss + config.critic_center_loss_weight * data.critic_center_loss
        + config.critic_l1_loss_weight * data.critic_l1_loss
        + config.critic_interpolation_loss_weight * data.critic_interpolation_loss,
    )

    calibration = load_patch_calibration(z_level, stats_dir=config.analysis_dir)
    assert calibration.range_patch_count == 6
    dx, dy = bilinear_cardinal_steps(parents.double())
    edges = torch.cat((dx.flatten(), dy.flatten()))
    assert (edges / calibration.cardinal_difference_asinh_divisor).asinh().square().mean().sqrt().item() == pytest.approx(1, rel=0.001)
    settings = json.loads((config.model_run_dir / "training_config.json").read_text())
    assert settings["reference_source"] == "fabdem_etopo"
    assert settings["reference_matching"] == "mean_centered_pooled_patch_distance"
    assert settings["fabdem_reference_z_level"] == fabdem_zoom
    assert settings["etopo_reference_z_level"] == 10
    assert settings["fabdem_range_cap"] == (z_level == 15)
    assert settings["reference_parent_candidates_per_batch"] == config.input_maps_per_batch
    assert settings["reference_match_temperature_m"] == config.reference_match_temperature_m
    assert settings["refiner_path"] is None
    assert settings["critic_interpolation_loss_weight"] == config.critic_interpolation_loss_weight
    assert settings["elevation_bounds_source"] == "measured_references"
    assert calibration.ranges.elevation.minimum == pytest.approx(normalize_elevation(-10_845))
    assert calibration.ranges.elevation.maximum == pytest.approx(normalize_elevation(raw.max().item()))
    assert data.real_patches.min().item() > calibration.ranges.elevation.minimum
    assert data.real_patches.max().item() < calibration.ranges.elevation.maximum
    model = train.save_zn_map_upscaler.call_args.args[0]
    assert model.global_clipper.min_x.item() == pytest.approx(calibration.ranges.elevation.minimum)
    assert model.global_clipper.max_x.item() == pytest.approx(calibration.ranges.elevation.maximum)
    assert model.residual_clipper.min_x.item() == pytest.approx(calibration.ranges.residual.minimum)
    assert model.residual_clipper.max_x.item() == pytest.approx(calibration.ranges.residual.maximum)
    report = config.analysis_dir / f"z{z_level}" / "fabdem_coverage" / config.run_dir.name
    assert settings["fabdem_coverage_path"] == str(report / "coverage.json")
    coverage = json.loads((report / "coverage.json").read_text())
    assert sum(coverage["fabdem_matches"]) == 4 and sum(coverage["etopo_matches"]) == 3
    assert sum(coverage["fabdem_retained"]) == sum(coverage["etopo_retained"]) == 3
    assert sum(coverage["unmatched"]) == 9
    assert sum(coverage["selected_parents"]) == 16
    assert sum(coverage["fabdem_candidates"]) == 16
    assert sum(coverage["etopo_candidates"]) == 2 * len(etopo_raw)
    assert sum(coverage["z10_uniform_parents"]) == 2 * len(maps)
    assert not (config.run_dir / "fabdem_coverage").exists()
    assert (report / "coverage.png").is_file()
    parent_pdf = torch.load(report / "z10_uniform_parents_patch_mean_pdf.pt", weights_only=True)
    fabdem_pdf = torch.load(report / "fabdem_candidates_patch_mean_pdf.pt", weights_only=True)
    torch.testing.assert_close(parent_pdf[0], fabdem_pdf[0])
    events = EventAccumulator(str(config.run_dir)).Reload()
    assert events.Scalars("references/fabdem_fraction")[-1].value == 4 / 8
    assert events.Scalars("references/etopo_fraction")[-1].value == 3 / 8
    assert events.Scalars("references/unmatched_fraction")[-1].value == 1 / 8
    assert events.Scalars("references/unmatched_fraction")[1].value == 1.0
    assert [event.value for event in events.Scalars("references/fabdem_matched_count")] == [4, 0, 4]
    assert [event.value for event in events.Scalars("references/etopo_matched_count")] == [3, 0, 3]
    for source in ("fabdem", "etopo"):
        assert [event.value for event in events.Scalars(f"references/{source}_retained_count")] == [3, 0, 3]
        scale_histogram = events.Histograms(f"references/{source}_range_scale")[-1].histogram_value
        assert scale_histogram.num == 3
        assert 0 <= scale_histogram.min <= scale_histogram.max <= 1
        if source == "fabdem" and z_level == 15:
            assert scale_histogram.max < 1
    assert [event.step for event in events.Scalars("loss/generator")] == [1, 3]
    assert events.Scalars("critic_interpolation/matched_fraction")[0].value == pytest.approx(
        changes.target.numel() / len(data.generated_patches),
    )
    for source in ("fabdem", "etopo"):
        for suffix in ("", "_cardinal_north_south", "_cardinal_east_west"):
            images = events.Images(f"images/real_patches_{source}{suffix}")
            assert [image.step for image in images] == [1, 3]
