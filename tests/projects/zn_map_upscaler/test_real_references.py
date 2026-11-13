"""Real reference selection preserves the upscaler's loss and gradient contracts."""

from dataclasses import asdict
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from terrain_higan.dataset_stats import TERRAIN_STATS, load_elevation_normalization
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.models.patch_critic import PatchCritic, CRITIC_LAYER_SPECS_BY_PATCH_SIZE
from terrain_higan.projects.scale_invariant_upscaler.models import (
    ScaleInvariantUpscaler, residual_output_scale,
)
from terrain_higan.projects.scale_invariant_upscaler.export import save_generator_checkpoint
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.stages import (
    MaterializedInputMapStage, UpscaleReferencePatchesStage,
    ZnUpscalerStepData, ZnUpscalerTrainStage, ZnUpscalerTensorBoardStage,
)
from terrain_higan.training import TrainingContext
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes
from terrain_higan.training.real_patches import SelectRealPatchesStage


def test_predecessor_calibration_fits_asinh_population_std_including_flat_inputs(tmp_path, monkeypatch):
    from terrain_higan.projects.zn_map_upscaler import reference_patches
    pattern = torch.tensor([[-1., 1., -1., 1., 0.]]).repeat(5, 1)[None, None].double()
    pattern /= pattern.std(correction=0)
    parents = pattern * torch.tensor([0., 1., 2., 3.], dtype=torch.float64).reshape(4, 1, 1, 1)
    monkeypatch.setattr(reference_patches, "parent_patch_batches", lambda *args, **kwargs: iter(parents.split(3)))
    config = ZnUpscalerConfig(z_level=11, analysis_dir=tmp_path, maps_dir=tmp_path / "maps")
    scale = reference_patches.calibrate_reference_patch_scale(config, sample_count=4, device="cpu", seed=123)
    assert torch.asinh(parents * scale).std(correction=0).item() == pytest.approx(1)
    assert reference_patches.load_reference_patch_scale(config) == scale
    assert not (config.analysis_dir / "z11" / "stats.json").exists()


@pytest.mark.parametrize("z_level", [11, 20])
def test_teacher_references_pass_original_parents_and_apply_zoom_once(z_level):
    from terrain_higan.projects.zn_map_upscaler.reference_patches import upscale_reference_patches

    teacher = ScaleInvariantUpscaler().double()
    teacher.set_patch_scale(z_level, 4.)
    parents = torch.arange(75, dtype=torch.float64).reshape(3, 1, 5, 5) / 100
    parents[1] = parents[0] * 3 + 100
    parents[2] = 12  # Flat parents may receive detail while retaining each parent mean.
    pattern = torch.tensor([[-1., 1.], [1., -1.]], dtype=torch.float64).repeat(5, 5)[None, None]
    seen = []
    teacher.register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
    handle = teacher.decoder_tail.register_forward_hook(lambda module, args, output: pattern.expand_as(output))
    try:
        result = upscale_reference_patches(teacher, parents, torch.zeros(3, 1, 15, 15, dtype=torch.float64), z_level)
    finally:
        handle.remove()
    torch.testing.assert_close(seen[0], parents, rtol=0, atol=0)
    expected = parents.repeat_interleave(2, -2).repeat_interleave(2, -1)
    expected = expected + pattern * residual_output_scale(z_level) / 4.
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.nn.functional.avg_pool2d(result, 2), parents)


class FieldModel(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.values = torch.nn.Parameter(torch.linspace(-0.1, 0.1, (size + 2)**2).reshape(1, 1, size + 2, size + 2))

    def forward(self, inputs, noise):
        residuals = self.values.expand(len(inputs), -1, -1, -1)
        return torch.cat((residuals, (residuals + 0.4).clamp(0.38, 0.42)), dim=1)


def make_stage(z_level=1, critic=None, device="cpu", **weights):
    config = ZnUpscalerConfig(z_level=z_level)
    size = config.patch_size
    probes = PatchHyperplanes(z_level=z_level, patch_size=size).to(device)
    model = FieldModel(size).to(device)
    critic = (critic if critic is not None else PatchCritic("c4/k3 c2/k1")).to(device)
    options = dict(hyperplane_loss_weight=1., residual_bounds_loss_weight=0., residual_map_mean_loss_weight=0.,
                   parent_mean_loss_weight=0., critic_center_loss_weight=1., critic_l1_loss_weight=0.01)
    options.update(weights)
    stage = ZnUpscalerTrainStage(
        model=model, critic=critic, probes=probes, z_level=z_level,
        model_optimizer=torch.optim.SGD(model.parameters(), lr=0.001),
        critic_optimizer=torch.optim.SGD(critic.parameters(), lr=0.001),
        patch_size=size, patches_per_batch=2, residual_limits=(-1., 1.), **options,
    )
    data = ZnUpscalerStepData()
    data.input_map = torch.zeros(2, 1, size // 2 + 9, size // 2 + 9, device=device)
    data.input_metric_patches = torch.zeros(2, 1, size // 2 + 1, size // 2 + 1, device=device)
    data.output_metric_rows = data.output_metric_columns = torch.zeros(2, dtype=torch.long, device=device)
    data.candidate_patches = torch.linspace(-0.3, 0.3, 8 * size * size, device=device).reshape(8, 1, size, size)
    context = TrainingContext(1, data)
    SelectRealPatchesStage(z_level=z_level, patch_mean_pdf=torch.tensor([[-1., 1.], [1., 1.]], device=device),
                           patches_per_batch=2).run(context)
    return stage, context, model, critic, probes


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_upscaled_references_and_generated_patches_use_matching_selected_parent_crops(tmp_path, device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA host required")
    device = torch.device(device_name)
    source = tmp_path / "z10"
    source.mkdir()
    maps = np.linspace(-0.3, 0.3, 4 * 32 * 32, dtype=np.float32).reshape(4, 1, 32, 32)
    np.save(source / "maps_000000.npy", maps)
    inputs = MaterializedInputMapStage(
        maps_dir=tmp_path, z_level=11, maps_per_batch=4, metric_patch_size=6,
        input_map_patch_mean_pdf=torch.tensor([[-1., 1.], [1., 1.]], device=device),
        selected_patch_count=2, inverse_pdf_weight_central_fraction=0.95,
        inverse_pdf_weight_cap_stddevs=5., device=device,
    )
    stage, context, model, critic, probes = make_stage(11, device=device)
    locations = torch.tensor([6, 8, 10, 12], device=device)
    selected = torch.tensor([3, 1], device=device)
    with (patch.object(inputs, "_sample_metric_coordinates", return_value=(locations, locations)),
          patch("terrain_higan.projects.zn_map_upscaler.stages.select_pdf_weighted_values", return_value=selected)):
        inputs.run(context)
    inputs.close()
    teacher = ScaleInvariantUpscaler().to(device)
    calls = []
    handle = teacher.register_forward_pre_hook(lambda module, args: calls.append((
        args[0].clone(), args[1].clone(), args[2].clone(), torch.is_grad_enabled(), module.training,
    )))
    teacher.set_patch_scale(11, 1.)
    references = UpscaleReferencePatchesStage(teacher, z_level=11)
    teacher_before = {key: value.clone() for key, value in teacher.state_dict().items()}
    crop_rows = torch.tensor([0, 1], device=device)
    crop_columns = torch.tensor([1, 0], device=device)
    with patch("torch.randint", side_effect=[crop_rows, crop_columns]):
        references.run(context)
    handle.remove()
    patches, noise, levels, grad_enabled, training = calls[0]
    torch.testing.assert_close(levels, torch.full((2,), 11, device=device))
    expected_parents = torch.stack([
        torch.from_numpy(maps[index, :, location + row:location + row + 5,
                                   location + column:location + column + 5])
        for index, location, row, column in ((3, 12, 0, 1), (1, 8, 1, 0))
    ]).to(device)
    torch.testing.assert_close(patches, expected_parents, rtol=0, atol=0)
    assert noise.shape == (2, 1, 15, 15)
    assert not grad_enabled and not training
    assert not context.step_data.real_patches.requires_grad
    assert not context.step_data.real_patches.is_inference()
    with torch.no_grad():
        expected_reals = teacher(expected_parents, noise, levels)
        full_output = model(context.step_data.input_map, torch.zeros(2, 4, 16, 16, device=device))[:, 1:]
        expected_generated = torch.stack([full_output[0, :, :10, 2:12], full_output[1, :, 2:12, :10]])
    stage.run(context)
    torch.testing.assert_close(context.step_data.real_patches, expected_reals)
    torch.testing.assert_close(context.step_data.generated_patches, expected_generated)
    assert torch.isfinite(context.step_data.generator_loss)
    assert torch.isfinite(context.step_data.critic_loss)
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value, teacher_before[key], rtol=0, atol=0)
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teacher.parameters())


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_reference_statistics_sampling_is_seeded_and_keeps_the_partial_batch(tmp_path, device_name):
    from terrain_higan.projects.zn_map_upscaler import reference_patches

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA host required")
    config = ZnUpscalerConfig(
        z_level=12, maps_dir=tmp_path / "maps", model_dir=tmp_path / "models/zn_map_upscaler",
        analysis_dir=tmp_path / "stats",
        input_maps_per_batch=4, patches_per_batch=2, input_map_total_samples=4,
    )
    stats_path = config.siu_input_scale_path
    stats_path.parent.mkdir(parents=True)
    stats_path.write_text(json.dumps({"siu_patch_scale": 3.5, "siu_normalization": "asinh"}))
    config.input_map_source_dir.mkdir(parents=True)
    maps = np.random.default_rng(42).normal(0.2, 0.01, (4, 1, 6, 7)).astype(np.float32)
    np.save(config.input_map_source_dir / "maps_000000.npy", maps)
    save_generator_checkpoint(ScaleInvariantUpscaler(), config.scale_invariant_upscaler_path,
                              normalization=asdict(load_elevation_normalization()))
    teachers, forwards = [], []
    actual_load = reference_patches.load_generator

    def load(*args, **kwargs):
        model = actual_load(*args, **kwargs)
        teachers.append(model)
        model.register_forward_hook(lambda module, inputs, output: forwards.append((
            inputs[0].clone(), output.clone(), inputs[2].clone(), torch.is_grad_enabled(), module.training,
        )))
        return model

    rng_before = torch.random.get_rng_state().clone()
    cuda_rng_before = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    with (patch.object(reference_patches, "load_generator", side_effect=load),
          patch("terrain_higan.projects.zn_map_upscaler.stages.select_pdf_weighted_values",
                side_effect=AssertionError("Calibration must not balance patch means")) as select):
        batches = list(reference_patches.reference_patch_batches(config, sample_count=5, device=device, seed=123))
    assert [len(target) for target, parent in batches] == [2, 2, 1]
    select.assert_not_called()
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    if cuda_rng_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(device), cuda_rng_before)
    for (target, parent), (seen_parent, seen_target, seen_levels, grad_enabled, training) in zip(batches, forwards):
        torch.testing.assert_close(seen_levels, torch.full((len(parent),), config.z_level, device=device))
        torch.testing.assert_close(parent, seen_parent, rtol=0, atol=0)
        torch.testing.assert_close(target, seen_target, rtol=0, atol=0)
        torch.testing.assert_close(target.mean((-2, -1)), parent.mean((-2, -1)))
        assert target.shape[1:] == (1, 10, 10) and parent.shape[1:] == (1, 5, 5)
        assert not grad_enabled and not training
        crops = torch.from_numpy(np.stack([
            source[:, row:row + 5, column:column + 5]
            for source in maps for row in range(2) for column in range(3)
        ])).to(device)
        assert all(torch.any((crops == sample).flatten(1).all(1)) for sample in parent)
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teachers[0].parameters())
    assert teachers[0].patch_scale_by_z[12] == 3.5
    repeated = list(reference_patches.reference_patch_batches(config, sample_count=5, device=device, seed=123))
    for actual, expected in zip(repeated, batches):
        for tensor, original in zip(actual, expected):
            torch.testing.assert_close(tensor, original, rtol=0, atol=0)


@pytest.mark.parametrize("z_level", [11, 12, 20])
def test_reference_statistics_balance_skewed_parent_means_and_keep_flats(tmp_path, z_level):
    from terrain_higan.projects.zn_map_upscaler import reference_patches

    config = ZnUpscalerConfig(z_level=z_level, maps_dir=tmp_path / "maps", patches_per_batch=128,
                              scale_invariant_upscaler_path=tmp_path / "generator.pt")
    config.scale_invariant_upscaler_path.touch()
    config.input_map_source_dir.mkdir(parents=True)
    # Different shard sizes must not give a map in the smaller shard more weight.
    maps = np.broadcast_to(np.array([0, 0, 0, 1, 2, 3], dtype=np.float32)[:, None, None, None], (6, 1, 5, 5))
    np.save(config.input_map_source_dir / "maps_000000.npy", maps[:1])
    np.save(config.input_map_source_dir / "maps_000001.npy", maps[1:])
    other_level = config.maps_dir / "z0"
    other_level.mkdir()
    np.save(other_level / "maps_000000.npy", np.full((1, 1, 5, 5), -999., dtype=np.float32))

    class Teacher(torch.nn.Module):
        noise_shape = (1, 15, 15)

        def set_patch_scale(self, z_level, scale):
            assert z_level == config.z_level and scale == 1.

        def forward(self, parents, noise, levels):
            assert (levels == z_level).all()
            return torch.nn.functional.interpolate(parents, scale_factor=2, mode="nearest")

    with patch.object(reference_patches, "load_generator", return_value=Teacher().eval()):
        batches = list(reference_patches.reference_patch_batches(
            config, sample_count=4096, device=torch.device("cpu"), seed=123, patch_scale=1.,
        ))
    parents = torch.cat([parent for target, parent in batches])
    targets = torch.cat([target for target, parent in batches])
    torch.testing.assert_close(targets.mean((-2, -1)), parents.mean((-2, -1)), rtol=0, atol=0)
    counts = torch.bincount(parents[:, 0, 0, 0].long(), minlength=4)
    assert counts.shape == (4,)
    assert torch.all((counts - 1024).abs() < 150)


def test_reference_statistics_sample_all_crop_origins_including_edges(tmp_path):
    from terrain_higan.projects.zn_map_upscaler import reference_patches

    config = ZnUpscalerConfig(z_level=11, maps_dir=tmp_path / "maps", patches_per_batch=256,
                              scale_invariant_upscaler_path=tmp_path / "generator.pt")
    config.scale_invariant_upscaler_path.touch()
    config.input_map_source_dir.mkdir(parents=True)
    source = np.arange(42, dtype=np.float32).reshape(1, 1, 6, 7)
    np.save(config.input_map_source_dir / "maps_000000.npy", source)
    teacher = Mock(noise_shape=(1, 15, 15), side_effect=lambda parent, noise, levels, **kwargs: parent)
    teacher.requires_grad_.return_value = teacher
    with patch.object(reference_patches, "load_generator", return_value=teacher):
        batches = list(reference_patches.reference_patch_batches(
            config, sample_count=256, device=torch.device("cpu"), seed=123, patch_scale=1.,
        ))
    parents = torch.cat([parent for target, parent in batches])
    assert set(parents[:, 0, 0, 0].tolist()) == {0., 1., 2., 7., 8., 9.}
    for parent in parents:
        origin = int(parent[0, 0, 0].item())
        row, column = divmod(origin, 7)
        torch.testing.assert_close(parent, torch.from_numpy(source[0, :, row:row + 5, column:column + 5]))


@pytest.mark.parametrize("z_level", [1, 3, 5, 10, 11, 20])
def test_selected_reals_are_unchanged_by_training_and_have_matching_counts(z_level):
    stage, context, model, critic, probes = make_stage(z_level)
    expected = context.step_data.real_patches.clone()
    stage.run(context)
    data = context.step_data
    torch.testing.assert_close(data.real_patches, expected, rtol=0, atol=0)
    assert data.real_patches.shape == data.generated_patches.shape
    torch.testing.assert_close(data.real_normalized, probes.normalize(expected))
    torch.testing.assert_close(data.real_patch_means, expected.mean((2, 3)))
    assert not data.real_patches.requires_grad


def test_statistics_rejects_incompatible_checkpoint_before_reading_maps(tmp_path):
    from terrain_higan.projects.zn_map_upscaler.reference_patches import reference_patch_batches

    config = ZnUpscalerConfig(z_level=11, maps_dir=tmp_path / "maps",
                              scale_invariant_upscaler_path=tmp_path / "old.pt")
    config.input_map_source_dir.mkdir(parents=True)
    np.save(config.input_map_source_dir / "maps_000000.npy", np.zeros((1, 1, 20, 20), dtype=np.float32))
    torch.save({"format_version": 3}, config.scale_invariant_upscaler_path)
    with (patch("terrain_higan.projects.zn_map_upscaler.reference_patches.np.load") as sample,
          pytest.raises(ValueError, match="checkpoint format 3")):
        list(reference_patch_batches(config, sample_count=2, device=torch.device("cpu"), seed=123, patch_scale=1.))
    sample.assert_not_called()


def test_optimizer_updates_do_not_cross_model_or_real_target_boundaries():
    stage, context, model, critic, probes = make_stage()
    real = context.step_data.real_patches.requires_grad_()
    model_before = {key: value.clone() for key, value in model.state_dict().items()}
    critic_before = {key: value.clone() for key, value in critic.state_dict().items()}
    actual_model_step = stage._model_optimizer.step
    actual_step = stage._critic_optimizer.step

    def model_step():
        for module, before in ((model, model_before), (critic, critic_before)):
            assert all(parameter.grad is not None for parameter in module.parameters())
            for key, value in module.state_dict().items():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        actual_model_step()
        for key, value in critic.state_dict().items():
            torch.testing.assert_close(value, critic_before[key], rtol=0, atol=0)

    def critic_step():
        model_after = {key: value.clone() for key, value in model.state_dict().items()}
        actual_step()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, model_after[key], rtol=0, atol=0)

    forwards = []
    handle = critic.register_forward_pre_hook(lambda module, inputs: forwards.append((
        module.training, inputs[0].requires_grad, inputs[1].requires_grad,
    )))
    with (patch.object(stage._model_optimizer, "step", side_effect=model_step),
          patch.object(stage._critic_optimizer, "step", side_effect=critic_step)):
        stage.run(context)
    handle.remove()
    assert forwards == [(True, True, True)]
    assert all(parameter.grad is None for parameter in (*model.parameters(), *critic.parameters()))
    assert any(not torch.equal(value, model_before[key]) for key, value in model.state_dict().items())
    assert real.grad is None


def test_generator_can_receive_adversarial_gradients_through_mean_context_alone():
    class MeanCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def refresh_clip_bounds(self, real_normalized, real_elevation):
            pass

        def forward(self, patches, means):
            return self.scale * means

    stage, context, model, critic, probes = make_stage(critic=MeanCritic(), hyperplane_loss_weight=0.)
    before = model.values.detach().clone()
    stage.run(context)
    assert model.values.detach().sum() > before.sum()


def test_elevation_histograms_use_identical_population_counts():
    stage, context, model, critic, probes = make_stage()
    stage.run(context)
    writer = Mock()
    logger = ZnUpscalerTensorBoardStage(writer, z_level=1, log_every_steps=1, image_every_steps=100)
    logger.run(context)
    histograms = {call.args[0]: call.args[1] for call in writer.add_histogram.call_args_list}
    assert histograms["elevations/real"].numel() == histograms["elevations/generated"].numel() == 32
    torch.testing.assert_close(histograms["elevations/real_means"], context.step_data.real_patches.mean((2, 3)))
    for index in range(16):
        torch.testing.assert_close(histograms[f"probes/{index}/generated"], context.step_data.generated_probe_scores[:, index])


@pytest.mark.parametrize("z_level", [1, 3, 5, 10, 11, 20])
def test_artifact_dataset_and_critic_selection_follow_target_level(tmp_path, z_level):
    config = ZnUpscalerConfig(z_level=z_level, model_dir=tmp_path / "models/zn_map_upscaler", analysis_dir=tmp_path)
    assert config.patch_mean_pdf_path == tmp_path / f"z{z_level}" / "patch_mean_pdf.pt"
    assert config.patch_generator_path == tmp_path / f"models/patch_generator_etopo/z{z_level}/latest/generator.pt"
    assert config.scale_invariant_upscaler_path == tmp_path / "models/scale_invariant_upscaler/latest/generator.pt"
    assert config.dataset_z_level == min(z_level, 10)
    assert config.critic_layer_specs == CRITIC_LAYER_SPECS_BY_PATCH_SIZE[config.patch_size]


@pytest.mark.parametrize("z_level", [1, 11, 20])
@pytest.mark.parametrize("source", ["real", "frozen"])
def test_training_reference_sources_only_require_their_own_artifacts(tmp_path, z_level, source):
    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(
        z_level=z_level, device="cpu", num_steps=2, minimum_steps=0, patches_per_batch=2,
        input_maps_per_batch=4, input_map_total_samples=4, model_dir=tmp_path / "models/zn_map_upscaler",
        maps_dir=tmp_path / "maps", analysis_dir=tmp_path, base_dir=tmp_path / "dataset",
        reference_source=source,
        model_layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1",
        generator_hyperplane_loss_weight=0.2, generator_residual_bounds_loss_weight=0.3,
        generator_residual_map_mean_loss_weight=0.4, generator_parent_mean_loss_weight=0.5,
        critic_center_loss_weight=0.6, critic_l1_loss_weight=0.02,
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    size = config.patch_size
    shard = config.base_dir / f"z{config.dataset_z_level}" / f"{size}x{size}" / "shard-000000"
    if z_level > 10:
        stats_path = config.siu_input_scale_path
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps({"siu_patch_scale": 1., "siu_normalization": "asinh"}))
        save_generator_checkpoint(ScaleInvariantUpscaler(), config.scale_invariant_upscaler_path,
                                  normalization=asdict(load_elevation_normalization()))
    elif source == "real":
        config.patch_mean_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.patch_mean_pdf_path)
        shard.parent.mkdir(parents=True)
        np.linspace(-3000., -1000., 4 * size * size, dtype=np.float32).tofile(shard)
    else:
        from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
        from terrain_higan.projects.patch_generator_etopo.export import save_generator_checkpoint as save_patch_generator

        reference = PatchGenerator(z_level=z_level, patch_size=size,
                                   patch_deviation_divisor=TERRAIN_STATS[z_level].patch_deviation_divisor)
        save_patch_generator(reference, config.patch_generator_path, z_level=z_level)

    class Inputs:
        def run(self, context):
            metric = config.input_metric_patch_size
            context.step_data.input_map = torch.zeros(2, 1, metric + 8, metric + 8)
            context.step_data.input_metric_patches = torch.zeros(2, 1, metric, metric)
            context.step_data.output_metric_rows = context.step_data.output_metric_columns = torch.zeros(2, dtype=torch.long)

        close = Mock()

    class Candidates:
        def run(self, context):
            context.step_data.candidate_patches = normalize_elevation(
                torch.from_numpy(np.fromfile(shard, dtype=np.float32)).reshape(4, 1, size, size))

    def analyze(config, device):
        config.input_map_patch_mean_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.input_map_patch_mean_pdf_path)

    inputs = Inputs()
    with (
        patch.object(train, "analyze_training_input_maps", side_effect=analyze),
        patch("terrain_higan.projects.zn_map_upscaler.train.MaterializedInputMapStage", return_value=inputs),
        patch("terrain_higan.projects.zn_map_upscaler.train.PatchLoaderStage", return_value=Candidates()) as load,
        patch.object(train, "_probe_model_save"),
        patch("terrain_higan.projects.zn_map_upscaler.train.ZnUpscalerTrainStage", wraps=ZnUpscalerTrainStage) as train_stage,
        patch("terrain_higan.projects.zn_map_upscaler.train.ZnUpscalerLargeMapPreviewStage"),
        patch("terrain_higan.projects.zn_map_upscaler.train.save_zn_map_upscaler", return_value=(config.model_path, config.pt2_path, config.onnx_path)) as save,
    ):
        train._train_and_save(config)
    save.assert_called_once()
    inputs.close.assert_called()
    if z_level <= 10 and source == "real":
        assert load.call_args.kwargs["z_level"] == min(z_level, 10)
        assert load.call_args.kwargs["patches_per_batch"] == config.input_maps_per_batch
    else:
        load.assert_not_called()
        assert not config.base_dir.exists() and not config.patch_mean_pdf_path.exists()
    recorded = json.loads((config.model_run_dir / "training_config.json").read_text())
    assert recorded["base_dir"] == str(config.base_dir.resolve())
    assert recorded["patch_mean_pdf_path"] == str(config.patch_mean_pdf_path.resolve())
    assert recorded["reference_source"] == ("scale_invariant" if z_level > 10 else source)
    if z_level > 10:
        assert recorded["scale_invariant_upscaler_path"] == str(config.scale_invariant_upscaler_path.resolve())
        assert "SIU" in recorded["reference_normalization"]
        assert recorded["siu_patch_scale"] == 1.
        assert "residual_log_scale_slope" in recorded["reference_upscaler_architecture"]
        assert recorded["reference_upscaler_architecture"]["patch_scales"][str(z_level)] == recorded["siu_patch_scale"]
        assert not config.patch_generator_path.exists()
    assert recorded["model_layer_specs"] == config.model_layer_specs
    assert recorded["sin_cos_frequencies"] == list(config.sin_cos_frequencies)
    assert train_stage.call_args.kwargs["model"].layer_specs == config.model_layer_specs
    for stage_name, config_name in (
        ("hyperplane_loss_weight", "generator_hyperplane_loss_weight"),
        ("residual_bounds_loss_weight", "generator_residual_bounds_loss_weight"),
        ("residual_map_mean_loss_weight", "generator_residual_map_mean_loss_weight"),
        ("parent_mean_loss_weight", "generator_parent_mean_loss_weight"),
        ("critic_center_loss_weight", "critic_center_loss_weight"),
        ("critic_l1_loss_weight", "critic_l1_loss_weight"),
    ):
        assert train_stage.call_args.kwargs[stage_name] == recorded[config_name] == getattr(config, config_name)
    assert json.loads((config.model_run_dir / "training_state.json").read_text())["steps"] == 2


def test_critic_receives_actual_loaded_patch_means():
    stage, context, model, critic, probes = make_stage()
    contexts = []
    handle = critic.register_forward_pre_hook(lambda module, inputs: contexts.append(inputs[1].detach().clone()))
    stage.run(context)
    handle.remove()
    data = context.step_data
    torch.testing.assert_close(contexts[0][:2], data.real_patches.mean((2, 3)))
    torch.testing.assert_close(contexts[0][2:], data.generated_patch_means)
    assert torch.isfinite(data.generator_loss)


def test_training_rejects_mismatched_real_and_fake_counts():
    stage, context, model, critic, probes = make_stage()
    context.step_data.real_patches = context.step_data.real_patches[:1]
    with pytest.raises(ValueError, match="shapes/counts"):
        stage.run(context)


def test_cli_keeps_explicit_counts_and_resolves_pdf_to_selected_level():
    from terrain_higan.projects.zn_map_upscaler import train
    with patch.object(torch.cuda, "is_available", return_value=True), patch.object(train, "train_zn_map_upscaler") as launch:
        train.main([
            "--z-level", "20", "--num-steps", "10", "--minimum-steps", "0",
            "--input-maps-per-batch", "8", "--patches-per-batch", "2",
            "--reference-source", "real", "--patch-generator-path", "models/custom.pt",
            "--scale-invariant-upscaler-path", "models/custom-upscaler.pt",
            "--generator-hyperplane-loss-weight", "2.5", "--critic-center-loss-weight", "0.7",
            "--critic-l1-loss-weight", "0.02",
        ])
    config = launch.call_args.args[0]
    assert config.patch_mean_pdf_path.name == "patch_mean_pdf.pt"
    assert config.reference_source == "real" and str(config.patch_generator_path) == "models/custom.pt"
    assert str(config.scale_invariant_upscaler_path) == "models/custom-upscaler.pt"
    assert (config.input_maps_per_batch, config.patches_per_batch) == (8, 2)
    assert (config.generator_hyperplane_loss_weight, config.critic_center_loss_weight, config.critic_l1_loss_weight) == (2.5, 0.7, 0.02)


@pytest.mark.parametrize("field", ["generator_hyperplane_loss_weight", "critic_center_loss_weight", "critic_l1_loss_weight"])
def test_negative_objective_weights_are_rejected(field):
    with pytest.raises(ValueError):
        ZnUpscalerConfig(**{field: -1.})



def test_missing_reals_fail_before_input_analysis(tmp_path):
    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(device="cpu", model_dir=tmp_path / "models/zn_map_upscaler", analysis_dir=tmp_path,
                             base_dir=tmp_path / "dataset", reference_source="real")
    config.patch_mean_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.patch_mean_pdf_path)
    config.base_dir.mkdir()
    error = FileNotFoundError
    with patch.object(train, "analyze_training_input_maps") as analyze, pytest.raises(error):
        train._train_and_save(config)
    analyze.assert_not_called()


@pytest.mark.parametrize("checkpoint", ["missing", "wrong_normalization"])
def test_invalid_scale_invariant_reference_fails_before_input_analysis(tmp_path, checkpoint):
    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(z_level=11, device="cpu", model_dir=tmp_path / "zn_map_upscaler")
    if checkpoint == "wrong_normalization":
        save_generator_checkpoint(ScaleInvariantUpscaler(), config.scale_invariant_upscaler_path,
                                  normalization={"mean_m": 0., "std_m": 1.})
    error = FileNotFoundError if checkpoint == "missing" else ValueError
    with patch.object(train, "analyze_training_input_maps") as analyze, pytest.raises(error):
        train._train_and_save(config)
    analyze.assert_not_called()
