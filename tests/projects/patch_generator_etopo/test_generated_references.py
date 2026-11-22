"""Cover recursive reference generation and the shard-free training path."""

from dataclasses import asdict, replace
import json

import pytest
import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig, synthetic_target_elevation_range_m
from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator, save_generator_checkpoint
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import GenerateReferencePatchesStage, PatchGeneratorStepData
from terrain_higan.projects.patch_generator_etopo.train import train_patch_generator
from terrain_higan.projects.stochastic_patch_refiner.export import save_generator as save_refiner
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner, expand_parent
from terrain_higan.training.training_loop import TrainingContext


@pytest.fixture
def config(tmp_path):
    return PatchGeneratorConfig(
        z_level=11, device="cuda:0", model_dir=tmp_path / "models", run_root=tmp_path / "runs",
        refiner_path=tmp_path / "refiner.pt", analysis_dir=tmp_path / "no-pdfs", base_dir=tmp_path / "no-shards",
        patches_per_batch=5, num_steps=1, minimum_steps=1,
        encoder_layer_specs="c8/k3 c4/k3/s2 c4/k3 c2/k3", generator_layer_specs="c8/k3 c4/k3 c1/k1",
        critic_layer_specs="c8/k3 c4/k2/d2 c4/k3 c4/k2 c1/k1",
    )


def save_predecessor(config, targets):
    predecessor = PatchGenerator(
        z_level=config.z_level - 1, patch_size=config.patch_size,
        encoder_layer_specs=config.encoder_layer_specs, generator_layer_specs=config.generator_layer_specs,
    )
    if targets is not None:
        with torch.no_grad():
            predecessor(torch.randn(len(targets), *predecessor.noise_shape), targets)
    save_generator_checkpoint(predecessor, config.predecessor_checkpoint, z_level=predecessor.z_level)


def test_generated_references_crop_before_refining_and_pair_with_actual_means(config, monkeypatch):
    from terrain_higan.projects.patch_generator_etopo import stages

    save_predecessor(config, torch.tensor([[-0.1], [0.1]]))
    save_refiner(PatchRefiner(), config.refiner_path, normalization=asdict(load_elevation_normalization()))
    stage = GenerateReferencePatchesStage(config, torch.device("cpu"))
    monkeypatch.setattr(stages, "REFERENCE_BATCH_SIZE", 2)
    sampled_means, full_patches, crops = [], [], []

    def capture_predecessor(model, inputs, output):
        assert torch.is_inference_mode_enabled() and not model.training
        assert not any(parameter.requires_grad for parameter in model.parameters())
        sampled_means.append(inputs[1])
        full_patches.append(output)

    def refine(refiner, parents):
        assert torch.is_inference_mode_enabled() and not refiner.training
        assert not any(parameter.requires_grad for parameter in refiner.parameters())
        crops.append(parents)
        return expand_parent(parents)

    monkeypatch.setattr(stages, "frozen_refinement", refine)
    monkeypatch.setattr(stages, "random_rotate_and_flip", lambda patches: patches.flip(-1))
    data = PatchGeneratorStepData()
    torch.manual_seed(18)
    with stage.predecessor.register_forward_hook(capture_predecessor):
        stage.run(TrainingContext(1, data))

    assert [len(batch) for batch in sampled_means] == [2, 2, 1]
    targets = torch.cat(sampled_means)
    minimum_m, maximum_m = synthetic_target_elevation_range_m(config.z_level)
    minimum, maximum = normalize_elevation(minimum_m), normalize_elevation(maximum_m)
    assert stage.target_range == pytest.approx((minimum, maximum))
    assert (targets >= minimum).all() and (targets <= maximum).all()
    assert (targets.abs() > 0.1).any()
    assert targets.unique().numel() == config.patches_per_batch
    parents = torch.cat(crops)
    windows = torch.cat(full_patches).unfold(2, 5, 1).unfold(3, 5, 1)
    matching_windows = (windows == parents[:, :, None, None]).all(dim=(-2, -1))
    assert matching_windows.flatten(1).any(dim=1).all()
    assert data.real_patches.shape == (config.patches_per_batch, 1, 10, 10)
    assert not data.real_patches.is_inference()
    torch.testing.assert_close(data.real_patches, expand_parent(parents).flip(-1))
    torch.testing.assert_close(data.target_elevation, parents.mean((2, 3)))
    assert not torch.allclose(data.target_elevation, targets)


def test_synthetic_target_range_reaches_earth_bounds_at_final_zoom(monkeypatch):
    from terrain_higan.projects.patch_generator_etopo import config as settings

    monkeypatch.setattr(settings, "MAX_Z_LEVEL", 20)
    assert synthetic_target_elevation_range_m(10) == (-10_773.0, 8_465.0)
    assert synthetic_target_elevation_range_m(11) == pytest.approx((-10_789.2, 8_503.3))
    assert synthetic_target_elevation_range_m(15) == (-10_854.0, 8_656.5)
    assert synthetic_target_elevation_range_m(20) == (-10_935.0, 8_848.0)
    monkeypatch.setattr(settings, "MAX_Z_LEVEL", 30)
    assert synthetic_target_elevation_range_m(20) == (-10_854.0, 8_656.5)
    assert synthetic_target_elevation_range_m(30) == (-10_935.0, 8_848.0)


@pytest.mark.cuda
@pytest.mark.export
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host required")
def test_train_two_synthetic_levels_from_exported_predecessors(config):
    save_predecessor(config, None)
    save_refiner(PatchRefiner(), config.refiner_path, normalization=asdict(load_elevation_normalization()))

    for z_level in (11, 12):
        level_config = replace(config, z_level=z_level)
        paths = train_patch_generator(level_config)
        latest = level_config.model_dir / f"z{z_level}/latest/generator.pt"
        assert latest.resolve() == paths["checkpoint"]
        model = load_patch_generator(latest, expected_z_level=z_level)
        metadata = json.loads(paths["metadata"].read_text())
        minimum, maximum = metadata["target_elevation_range"]
        assert minimum == model.min_target_elevation.item()
        assert maximum == model.max_target_elevation.item()
        assert minimum < maximum
        assert paths["pt2"].is_file() and paths["onnx"].is_file()
