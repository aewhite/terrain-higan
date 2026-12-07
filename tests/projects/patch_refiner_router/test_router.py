import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.patch_refiner_router import train
from terrain_higan.projects.patch_refiner_router.config import PatchRefinerRouterConfig
from terrain_higan.projects.patch_refiner_router.data import build_training_loader, open_batches
from terrain_higan.projects.patch_refiner_router.export import load_router, save_router
from terrain_higan.projects.patch_refiner_router.models import PatchRefinerRouter
from terrain_higan.projects.patch_refiner_router.visualization import weight_by_elevation_figure
from terrain_higan.training.patch_calibration import generate_patch_calibration, load_patch_calibration


def _write_inputs(config):
    patches = config.base_dir / f"z{config.z_level}/10x10"
    patches.mkdir(parents=True)
    config.predecessor_dir.mkdir(parents=True)
    normalization = load_elevation_normalization()
    for index in range(2):
        # The 2x2 pooling result has a known step of two in normalized units.
        grid = np.broadcast_to(np.arange(10, dtype=np.float32), (4, 1, 10, 10)) + 20 * index
        meters = grid * normalization.std_m + normalization.mean_m
        meters.astype(np.float32).tofile(patches / f"shard-{index:06}")
        # Distinct maps have disjoint value ranges and a horizontal step of one.
        maps = np.broadcast_to(np.arange(8, dtype=np.float32), (4, 1, 8, 8))
        maps = maps + (10 * np.arange(4, dtype=np.float32))[:, None, None, None] + 100 * index
        np.save(config.predecessor_dir / f"maps_{index:04}.npy", maps)


def test_parent_batches_pool_normalize_and_hold_out_whole_files(tmp_path):
    config = PatchRefinerRouterConfig(z_level=12, patches_per_class=4,
                                     base_dir=tmp_path / "fabdem", maps_dir=tmp_path / "maps")
    assert config.predecessor_dir == tmp_path / "maps/z11s"
    _write_inputs(config)
    train_batches, validation = open_batches(config, load_elevation_normalization())
    training_patches, labels = train_batches.sample(4)
    validation_patches, _ = validation.sample(4)
    assert training_patches.shape == (8, 1, 5, 5)
    torch.testing.assert_close(labels, torch.tensor([1., 1., 1., 1., 0., 0., 0., 0.]))
    for patches in (training_patches, validation_patches):
        torch.testing.assert_close(patches[:4].diff(dim=-1), torch.full((4, 1, 5, 4), 2.))
        torch.testing.assert_close(patches[4:].diff(dim=-1), torch.ones(4, 1, 5, 4))
        assert (patches[4:, 0, 0, 0] // 10).unique().numel() == 4
    assert abs((training_patches[0, 0, 0, 0] - validation_patches[0, 0, 0, 0]).item()) == 20
    assert training_patches[4].mean() // 100 != validation_patches[4].mean() // 100


def test_parallel_prefetch_matches_seeded_inline_batches(tmp_path):
    config = PatchRefinerRouterConfig(z_level=11, patches_per_class=3, num_steps=6,
                                     loading_workers=2, base_dir=tmp_path / "fabdem", maps_dir=tmp_path / "maps")
    _write_inputs(config)
    batches, _ = open_batches(config, load_elevation_normalization())
    device = torch.device("cpu")
    parallel = build_training_loader(config, batches, device=device)
    inline = build_training_loader(replace(config, loading_workers=0), batches, device=device)

    observed = []
    for (parallel_patches, parallel_labels), (inline_patches, inline_labels) in zip(parallel, inline, strict=True):
        torch.testing.assert_close(parallel_patches, inline_patches)
        torch.testing.assert_close(parallel_labels, inline_labels)
        observed.append(parallel_patches)
    assert len(observed) == config.num_steps
    assert any(not torch.equal(patches, observed[0]) for patches in observed[1:])


def test_fixed_structure_features_and_checkpoint_eval_parity(tmp_path):
    model = PatchRefinerRouter(structure_vs=2, structure_vh=3)
    grid = torch.arange(25, dtype=torch.float32).reshape(1, 1, 5, 5) / 100
    patches = torch.cat((grid, grid * 0.01 + 2, torch.full_like(grid, 4)))
    mean = patches.mean(dim=(2, 3), keepdim=True)
    expected = torch.cat((mean.flatten(1), (2 * torch.asinh(3 * (patches - mean))).flatten(1)), dim=1)
    torch.testing.assert_close(model.features(patches), expected)
    assert model.features(patches)[1, 1:].abs().max() < model.features(patches)[0, 1:].abs().max()
    logits = model(patches)
    torch.testing.assert_close(model.eval()(patches), logits.sigmoid())

    path = tmp_path / "router.pt"
    normalization = asdict(load_elevation_normalization())
    save_router(model, path, z_level=11, normalization=normalization)
    rng = torch.get_rng_state()
    frozen = load_router(path, expected_z_level=11, expected_normalization=normalization)
    assert torch.equal(rng, torch.get_rng_state())
    assert not frozen.training and not any(parameter.requires_grad for parameter in frozen.parameters())
    assert frozen.state_dict().keys() == model.state_dict().keys()
    torch.testing.assert_close(frozen(patches), logits.sigmoid())
    with pytest.raises(ValueError, match="Expected a z12 router"):
        load_router(path, expected_z_level=12)


def test_elevation_weight_chart_displays_percentages_and_sample_counts_by_source():
    elevations = np.array([-10, -10, 10, -10, 10, 10])
    weights = np.array([0., 1., 0.8, 0., 1., 1.])
    labels = np.array([1, 1, 1, 0, 0, 0])
    figure = weight_by_elevation_figure(elevations, weights, labels)
    for index, expected_counts in enumerate(([2, 1], [1, 2])):
        percentages = figure.axes[index].collections[0].get_array().reshape(20, 32).filled(0)
        counts = figure.axes[index + 2].patches[0].get_data().values
        np.testing.assert_array_equal(counts[[0, -1]], expected_counts)
        np.testing.assert_array_equal(percentages.sum(axis=0)[counts > 0], [100, 100])
    np.testing.assert_array_equal(figure.axes[0].collections[0].get_array().reshape(20, 32)[[0, -1], 0], [50, 50])


def test_training_uses_z11_fit_and_publishes_checkpoint_and_logs(tmp_path):
    config = PatchRefinerRouterConfig(
        z_level=12, num_steps=2, patches_per_class=3, validation_patches_per_class=4, loading_workers=0,
        base_dir=tmp_path / "fabdem", maps_dir=tmp_path / "maps", calibration_dir=tmp_path / "stats",
        model_dir=tmp_path / "models", run_root=tmp_path / "runs", run_name="smoke",
    )
    _write_inputs(config)
    z11_shards = config.base_dir / "z11/10x10"
    z11_shards.mkdir(parents=True)
    patches = torch.randn(8, 1, 10, 10, generator=torch.Generator().manual_seed(14)) * 100
    patches.numpy().tofile(z11_shards / "shard-000000")
    generate_patch_calibration(11, base_dir=config.base_dir, stats_dir=config.calibration_dir,
                               sample_size=8, batch_size=4, device="cpu")
    fit = load_patch_calibration(11, stats_dir=config.calibration_dir).asinh.structure

    torch.manual_seed(config.seed)
    initial = dict(PatchRefinerRouter(structure_vs=fit.vs, structure_vh=fit.vh).named_parameters())
    path = train._train_router(config, torch.device("cpu"))
    assert path == config.model_run_dir / "router.pt"
    assert (config.model_level_dir / "latest").resolve() == config.model_run_dir
    model = load_router(path, expected_z_level=12)
    assert model.structure_vs.item() == pytest.approx(fit.vs)
    assert model.structure_vh.item() == pytest.approx(fit.vh)
    assert any(not torch.equal(value, initial[key]) for key, value in model.named_parameters())
    settings = json.loads((path.parent / "training_config.json").read_text())
    assert settings["calibration_z_level"] == 11
    events = EventAccumulator(str(config.run_dir)).Reload()
    assert events.Scalars("loss/train_bce")[-1].step == 2
    assert events.Scalars("loss/validation_bce")[-1].step == 2
    assert events.Scalars("accuracy/validation_generated")
    assert events.Histograms("fabdem_weight/fabdem")
    assert events.Images("fabdem_weight/by_elevation")[-1].step == 2
    assert events.Images("validation/uncertain_generated")
