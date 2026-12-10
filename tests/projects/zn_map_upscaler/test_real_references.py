"""Real reference selection preserves the upscaler's loss and gradient contracts."""

from dataclasses import asdict
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.projects.zn_map_upscaler.config import CRITIC_LAYER_SPECS_BY_PATCH_SIZE
from terrain_higan.training.patch_calibration import AsinhFit, load_patch_calibration
from terrain_higan.projects.zn_map_upscaler.models import ZnPatchCritic
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner, frozen_refinement
from terrain_higan.projects.stochastic_patch_refiner.export import save_generator
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.stages import (
    MaterializedInputMapStage, RefineReferencePatchesStage,
    ZnUpscalerStepData, ZnUpscalerTrainStage, ZnUpscalerTensorBoardStage,
    _extract_refiner_noise,
)
from terrain_higan.training import TrainingContext
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.training.real_patches import SelectRealPatchesStage


class FieldModel(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("cardinal_difference_asinh_divisor", torch.tensor(1.0))
        self.values = torch.nn.Parameter(torch.linspace(-0.1, 0.1, (size + 2)**2).reshape(1, 1, size + 2, size + 2))

    def forward(self, inputs, noise):
        residuals = self.values.expand(len(inputs), -1, -1, -1)
        return torch.cat((residuals, residuals, (residuals + 0.4).clamp(0.38, 0.42)), dim=1)


def make_stage(z_level=1, critic=None, device="cpu", **weights):
    config = ZnUpscalerConfig(z_level=z_level)
    size = config.patch_size
    probes = RandomHyperplanes(patch_size=size).to(device)
    model = FieldModel(size).to(device)
    critic = (critic if critic is not None else ZnPatchCritic("c4/k3 c2/k1")).to(device)
    options = dict(hyperplane_loss_weight=1.,
                   parent_mean_loss_weight=0., critic_center_loss_weight=1., critic_l1_loss_weight=0.01)
    options.update(weights)
    stage = ZnUpscalerTrainStage(
        model=model, critic=critic, probes=probes,
        model_optimizer=torch.optim.SGD(model.parameters(), lr=0.001),
        critic_optimizer=torch.optim.SGD(critic.parameters(), lr=0.001),
        patch_size=size, patches_per_batch=2, **options,
    )
    data = ZnUpscalerStepData()
    data.input_map = torch.zeros(2, 1, size // 2 + 9, size // 2 + 9, device=device)
    data.input_metric_patches = torch.zeros(2, 1, size // 2 + 1, size // 2 + 1, device=device)
    data.output_metric_rows = data.output_metric_columns = torch.zeros(2, dtype=torch.long, device=device)
    data.candidate_patches = torch.linspace(-0.3, 0.3, 8 * size * size, device=device).reshape(8, 1, size, size)
    context = TrainingContext(1, data)
    SelectRealPatchesStage(patch_mean_pdf=torch.tensor([[-1., 1.], [1., 1.]], device=device),
                           patches_per_batch=2).run(context)
    return stage, context, model, critic, probes


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_augmented_references_and_generated_patches_use_matching_selected_parent_crops(tmp_path, device_name):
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
    teacher = PatchRefiner().to(device)
    references = RefineReferencePatchesStage(teacher, augment_real_patches=True)
    teacher_before = {key: value.clone() for key, value in teacher.state_dict().items()}
    crop_rows = torch.tensor([0, 1], device=device)
    crop_columns = torch.tensor([1, 0], device=device)
    transforms = torch.tensor([5, 2], device=device).reshape(2, 1, 1, 1)
    with (
        patch("torch.randint", side_effect=[crop_rows, crop_columns, transforms]),
        patch.object(teacher, "forward_prepared", wraps=teacher.forward_prepared) as forward,
    ):
        references.run(context)
    prepared, noise = forward.call_args.args
    expected_parents = torch.stack([
        torch.from_numpy(maps[index, :, location + row:location + row + 5,
                                   location + column:location + column + 5])
        for index, location, row, column in ((3, 12, 0, 1), (1, 8, 1, 0))
    ]).to(device)
    torch.testing.assert_close(prepared.patch, expected_parents, rtol=0, atol=0)
    torch.testing.assert_close(prepared.mean, expected_parents.mean((2, 3)))
    assert noise.shape == (2, 9, 5, 5)
    assert not teacher.training
    assert not context.step_data.real_patches.requires_grad
    assert not context.step_data.real_patches.is_inference()
    with torch.no_grad():
        refined = teacher(expected_parents, expected_parents.mean((2, 3)), noise)
        expected_reals = torch.stack((refined[0].transpose(-2, -1).flip(-1), refined[1].flip(-2)))
        full_output = model(context.step_data.input_map, torch.zeros(2, 4, 16, 16, device=device))[:, 2:]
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
        analysis_dir=tmp_path / "stats", use_fabdem_references=False,
        input_maps_per_batch=4, patches_per_batch=2, input_map_total_samples=4,
    )
    config.input_map_source_dir.mkdir(parents=True)
    maps = np.random.default_rng(42).normal(0.2, 0.01, (4, 1, 6, 7)).astype(np.float32)
    np.save(config.input_map_source_dir / "maps_000000.npy", maps)
    save_generator(PatchRefiner(config.refiner_z_level), config.refiner_path,
                              normalization=asdict(load_elevation_normalization()))
    teachers = []
    actual_load = reference_patches.load_generator

    def load(*args, **kwargs):
        model = actual_load(*args, **kwargs)
        teachers.append(model)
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
    for target, parent in batches:
        torch.testing.assert_close(torch.nn.functional.avg_pool2d(target, 2), parent)
        assert target.shape[1:] == (1, 10, 10) and parent.shape[1:] == (1, 5, 5)
        assert not target.requires_grad and not teachers[0].training
        crops = torch.from_numpy(np.stack([
            source[:, row:row + 5, column:column + 5]
            for source in maps for row in range(2) for column in range(3)
        ])).to(device)
        assert all(torch.any((crops == sample).flatten(1).all(1)) for sample in parent)
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teachers[0].parameters())
    repeated = list(reference_patches.reference_patch_batches(config, sample_count=5, device=device, seed=123))
    for actual, expected in zip(repeated, batches):
        for tensor, original in zip(actual, expected):
            torch.testing.assert_close(tensor, original, rtol=0, atol=0)


@pytest.mark.parametrize("z_level", [11, 12, 20])
def test_reference_statistics_balance_skewed_parent_means_and_keep_flats(tmp_path, z_level):
    from terrain_higan.projects.zn_map_upscaler import reference_patches

    config = ZnUpscalerConfig(z_level=z_level, maps_dir=tmp_path / "maps", patches_per_batch=128,
                              model_dir=tmp_path / "models/zn_map_upscaler", use_fabdem_references=False)
    config.refiner_path.parent.mkdir(parents=True)
    config.refiner_path.touch()
    config.input_map_source_dir.mkdir(parents=True)
    # Different shard sizes must not give a map in the smaller shard more weight.
    maps = np.broadcast_to(np.array([0, 0, 0, 1, 2, 3], dtype=np.float32)[:, None, None, None], (6, 1, 5, 5))
    np.save(config.input_map_source_dir / "maps_000000.npy", maps[:1])
    np.save(config.input_map_source_dir / "maps_000001.npy", maps[1:])
    other_level = config.maps_dir / "z0"
    other_level.mkdir()
    np.save(other_level / "maps_000000.npy", np.full((1, 1, 5, 5), -999., dtype=np.float32))

    teacher = Mock(side_effect=AssertionError("Flat parents need no refiner forward"))
    teacher.z_level, teacher.patch_size = config.refiner_z_level, config.patch_size

    with patch.object(reference_patches, "load_generator", return_value=teacher):
        batches = list(reference_patches.reference_patch_batches(
            config, sample_count=4096, device=torch.device("cpu"), seed=123,
        ))
    parents = torch.cat([parent for target, parent in batches])
    targets = torch.cat([target for target, parent in batches])
    torch.testing.assert_close(targets.mean((-2, -1)), parents.mean((-2, -1)), rtol=0, atol=0)
    counts = torch.bincount(parents[:, 0, 0, 0].long(), minlength=4)
    assert counts.shape == (4,)
    assert torch.all((counts - 1024).abs() < 150)


def test_reference_statistics_sample_all_crop_origins_including_edges(tmp_path):
    from terrain_higan.projects.zn_map_upscaler import reference_patches

    config = ZnUpscalerConfig(z_level=11, maps_dir=tmp_path / "maps", patches_per_batch=256)
    config.input_map_source_dir.mkdir(parents=True)
    source = np.arange(42, dtype=np.float32).reshape(1, 1, 6, 7)
    np.save(config.input_map_source_dir / "maps_000000.npy", source)
    parents = torch.cat(list(reference_patches.parent_patch_batches(
        config, sample_count=256, device=torch.device("cpu"), seed=123,
    )))
    assert set(parents[:, 0, 0, 0].tolist()) == {0., 1., 2., 7., 8., 9.}
    for parent in parents:
        row, column = divmod(int(parent[0, 0, 0].item()), 7)
        torch.testing.assert_close(parent, torch.from_numpy(source[0, :, row:row + 5, column:column + 5]))


@pytest.mark.parametrize("z_level", [1, 3, 5, 10, 11, 20])
def test_selected_reals_are_unchanged_by_training_and_have_matching_counts(z_level):
    stage, context, model, critic, probes = make_stage(z_level)
    expected = context.step_data.real_patches.clone()
    stage.run(context)
    data = context.step_data
    torch.testing.assert_close(data.real_patches, expected, rtol=0, atol=0)
    assert data.real_patches.shape == data.generated_patches.shape
    expected_details = (expected - expected.mean((-2, -1), keepdim=True)).asinh()
    torch.testing.assert_close(data.real_normalized, expected_details)
    assert not data.real_patches.requires_grad


def test_statistics_rejects_incompatible_checkpoint_before_reading_maps(tmp_path):
    from terrain_higan.projects.zn_map_upscaler.reference_patches import reference_patch_batches

    config = ZnUpscalerConfig(z_level=11, maps_dir=tmp_path / "maps", model_dir=tmp_path / "models/zn_map_upscaler",
                              use_fabdem_references=False)
    config.input_map_source_dir.mkdir(parents=True)
    np.save(config.input_map_source_dir / "maps_000000.npy", np.zeros((1, 1, 20, 20), dtype=np.float32))
    config.refiner_path.parent.mkdir(parents=True)
    torch.save({"format_version": 3}, config.refiner_path)
    with (patch("terrain_higan.projects.zn_map_upscaler.reference_patches.np.load") as sample,
          pytest.raises(ValueError, match="Unsupported stochastic patch refiner checkpoint")):
        list(reference_patch_batches(config, sample_count=2, device=torch.device("cpu"), seed=123))
    sample.assert_not_called()


def test_statistics_rejects_a_checkpoint_for_the_wrong_refiner_zoom(tmp_path):
    from terrain_higan.projects.zn_map_upscaler.reference_patches import reference_patch_batches

    config = ZnUpscalerConfig(z_level=14, maps_dir=tmp_path / "maps", model_dir=tmp_path / "models/zn_map_upscaler",
                              use_fabdem_references=False)
    save_generator(PatchRefiner(10), config.refiner_path, normalization=asdict(load_elevation_normalization()))
    with pytest.raises(ValueError, match="Expected a z14 main refiner"):
        list(reference_patch_batches(config, sample_count=2, device=torch.device("cpu"), seed=123))


def test_optimizer_updates_do_not_cross_model_or_real_target_boundaries():
    stage, context, model, critic, probes = make_stage()
    real = context.step_data.real_patches.requires_grad_()
    model_before = {key: value.detach().clone() for key, value in model.named_parameters()}
    critic_before = {key: value.detach().clone() for key, value in critic.named_parameters()}
    actual_model_step = stage._model_optimizer.step
    actual_step = stage._critic_optimizer.step

    def model_step():
        for module, before in ((model, model_before), (critic, critic_before)):
            assert all(parameter.grad is not None for parameter in module.parameters())
            for key, value in module.named_parameters():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        actual_model_step()
        for key, value in critic.named_parameters():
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
    assert any(not torch.equal(value, model_before[key]) for key, value in model.named_parameters())
    assert real.grad is None


@pytest.mark.parametrize("use_patch_mean", [False, True])
def test_generator_receives_adversarial_gradients_through_detail_and_mean(use_patch_mean):
    class SingleInputCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, patches, means):
            return self.scale * (means if use_patch_mean else patches[..., 0, 0])

    stage, context, model, critic, probes = make_stage(
        critic=SingleInputCritic(), hyperplane_loss_weight=0.,
    )
    context.step_data.real_patches[..., ::2] = -1
    context.step_data.real_patches[..., 1::2] = 1
    before = model.values.detach().clone()
    stage.run(context)
    assert not torch.equal(model.values.detach(), before)


def test_elevation_histograms_use_identical_population_counts():
    stage, context, model, critic, probes = make_stage()
    stage.run(context)
    writer = Mock()
    logger = ZnUpscalerTensorBoardStage(writer, log_every_steps=1, image_every_steps=100)
    logger.run(context)
    histograms = {call.args[0]: call.args[1] for call in writer.add_histogram.call_args_list}
    assert histograms["elevations/real"].numel() == histograms["elevations/generated"].numel() == 32
    torch.testing.assert_close(histograms["elevations/real_means"], context.step_data.real_patches.mean((2, 3)))
    for index in range(16):
        torch.testing.assert_close(histograms[f"probes/{index}/generated"], context.step_data.generated_probe_scores[:, index])


@pytest.mark.parametrize("z_level", [1, 3, 5, 10, 11, 12, 13, 14, 15, 20])
def test_artifact_dataset_and_critic_selection_follow_target_level(tmp_path, z_level):
    config = ZnUpscalerConfig(z_level=z_level, model_dir=tmp_path / "models/zn_map_upscaler", analysis_dir=tmp_path)
    assert config.patch_mean_pdf_path == tmp_path / f"z{z_level}" / "patch_mean_pdf.pt"
    refiner_zoom = 10 if 11 <= z_level <= 14 else min(z_level, 14)
    assert config.refiner_z_level == refiner_zoom
    assert config.refiner_path == tmp_path / f"models/stochastic_patch_refiner/z{refiner_zoom}/latest/generator.pt"
    assert config.uses_main_refiner == (z_level >= 15)
    assert config.use_fabdem_references == (11 <= z_level <= 14)
    assert config.critic_interpolation_loss_weight == 0
    assert config.critic_layer_specs == CRITIC_LAYER_SPECS_BY_PATCH_SIZE[config.patch_size]


@pytest.mark.parametrize("z_level", [1, 10])
def test_training_etopo_references_use_calibration(tmp_path, z_level, write_calibration):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(
        z_level=z_level, device="cpu", num_steps=2, minimum_steps=0,
        patches_per_batch=2, log_every_steps=1,
        input_maps_per_batch=4, input_map_total_samples=4, model_dir=tmp_path / "models/zn_map_upscaler",
        maps_dir=tmp_path / "maps", analysis_dir=tmp_path, base_dir=tmp_path / "dataset",
        model_layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3",
        generator_hyperplane_loss_weight=0.2,
        generator_parent_mean_loss_weight=0.5,
        critic_center_loss_weight=0.6, critic_l1_loss_weight=0.02,
        critic_interpolation_loss_weight=0.75 if z_level == 1 else 0.0,
        adam_betas=(0.5, 0.9),
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    size = config.patch_size
    shard = config.base_dir / f"z{z_level}" / f"{size}x{size}" / "shard-000000"
    calibration = write_calibration(config)
    if config.critic_interpolation_loss_weight:
        save_generator(PatchRefiner(z_level), config.refiner_path, normalization=asdict(load_elevation_normalization()))
    if z_level == 10:
        calibration_path = config.analysis_dir / "z10/calibration.json"
        old_calibration = json.loads(calibration_path.read_text())
        del old_calibration["cardinal_difference_asinh_divisor"]
        old_calibration["cardinal_difference_rms"] = 0.2
        calibration_path.write_text(json.dumps(old_calibration))
    config.patch_mean_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.patch_mean_pdf_path)
    shard.parent.mkdir(parents=True)
    np.linspace(-3000., -1000., 4 * size * size, dtype=np.float32).tofile(shard)

    divisors_before_update = []

    class Inputs:
        def run(self, context):
            metric = config.input_metric_patch_size
            model = train_stage.call_args.kwargs["model"]
            divisors_before_update.append(model.cardinal_difference_asinh_divisor.item())
            context.step_data.input_map = torch.zeros(2, 1, metric + 8, metric + 8)
            if context.step_number == 1:
                context.step_data.input_map[..., 1::2] = 0.125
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
        patch.object(train, "generate_patch_calibration",
                     side_effect=lambda *args, **kwargs: write_calibration(config)) as generate_calibration,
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
    events = EventAccumulator(str(config.run_dir)).Reload()
    if z_level == 10:
        generate_calibration.assert_called_once_with(z_level, base_dir=config.base_dir,
                                                     stats_dir=config.analysis_dir, device=torch.device("cpu"))
    else:
        generate_calibration.assert_not_called()
    assert divisors_before_update == [pytest.approx(calibration.cardinal_difference_asinh_divisor)] * config.num_steps
    load.assert_called_once()
    assert load.call_args.kwargs["z_level"] == z_level
    assert load.call_args.kwargs["patches_per_batch"] == config.input_maps_per_batch
    recorded = json.loads((config.model_run_dir / "training_config.json").read_text())
    assert recorded["base_dir"] == str(config.base_dir.resolve())
    assert recorded["patch_mean_pdf_path"] == str(config.patch_mean_pdf_path.resolve())
    assert recorded["reference_source"] == "real"
    assert recorded["model_layer_specs"] == config.model_layer_specs
    assert recorded["patch_calibration"] == asdict(calibration)
    kwargs = train_stage.call_args.kwargs
    if config.critic_interpolation_loss_weight:
        refiner = kwargs["refiner"]
        assert refiner.z_level == z_level and not refiner.training
        assert all(not parameter.requires_grad and parameter.grad is None for parameter in refiner.parameters())
        assert recorded["refiner_path"] == str(config.refiner_path.resolve())
    else:
        assert kwargs["refiner"] is None
    assert kwargs["structure_fit"] == calibration.asinh.structure
    assert kwargs["residual_geometric_mean"] == calibration.residual_geometric_mean
    model = kwargs["model"]
    assert model.output_response.vs.item() == pytest.approx(calibration.asinh.residual.vs)
    assert model.output_response.vh.item() == pytest.approx(calibration.asinh.residual.vh)
    assert model.cardinal_difference_asinh_divisor.item() == pytest.approx(calibration.cardinal_difference_asinh_divisor)
    for optimizer in (kwargs["model_optimizer"], kwargs["critic_optimizer"]):
        for parameter in optimizer.param_groups[0]["params"]:
            assert optimizer.state[parameter]["step"].item() == 2
    for stage_name, config_name in (
        ("hyperplane_loss_weight", "generator_hyperplane_loss_weight"),
        ("parent_mean_loss_weight", "generator_parent_mean_loss_weight"),
        ("critic_center_loss_weight", "critic_center_loss_weight"),
        ("critic_l1_loss_weight", "critic_l1_loss_weight"),
        ("critic_interpolation_loss_weight", "critic_interpolation_loss_weight"),
    ):
        assert train_stage.call_args.kwargs[stage_name] == recorded[config_name] == getattr(config, config_name)
    state = json.loads((config.model_run_dir / "training_state.json").read_text())
    assert state["steps"] == state["export_step"] == 2
    assert state["export_parent_mean_mse"] is None
    assert not (config.model_run_dir / "best_generator.safetensors").exists()


def test_critic_and_hyperplanes_receive_same_asinh_normalized_patches():
    structure_fit = AsinhFit(0.8, 3.0, 1.0, 5.0)
    stage, context, _, critic, probes = make_stage(structure_fit=structure_fit)
    critic_inputs, probe_inputs = [], []
    handles = [
        critic.register_forward_pre_hook(lambda module, inputs: critic_inputs.append(inputs)),
        probes.register_forward_pre_hook(lambda module, inputs: probe_inputs.append(inputs[0])),
    ]
    try:
        stage.run(context)
    finally:
        for handle in handles:
            handle.remove()
    data = context.step_data
    (details, means), = critic_inputs
    patches = torch.cat((data.real_patches, data.generated_patches))
    expected_means = patches.mean((-2, -1), keepdim=True)
    torch.testing.assert_close(means, expected_means.flatten(1))
    expected = 0.8 * (3 * (patches - expected_means)).asinh()
    torch.testing.assert_close(details, expected)
    generated, real = probe_inputs
    torch.testing.assert_close(details, torch.cat((real, generated)), rtol=0, atol=0)
    torch.testing.assert_close(details, torch.cat((data.real_normalized, data.generated_normalized)), rtol=0, atol=0)
    assert torch.isfinite(data.generator_loss)


def test_critic_can_score_mean_elevation_with_identical_patch_detail():
    critic = ZnPatchCritic("c1/k1")
    first = critic.first_layer
    assert first.conv.in_channels == 1
    with torch.no_grad():
        first.linear.weight.zero_()
        first.linear.bias.zero_()
        first.linear.weight[:, 1].fill_(1.0)
    details = torch.zeros(2, 1, 2, 2)
    means = torch.tensor([[-1.0], [2.0]])
    torch.testing.assert_close(critic(details, means), means.expand(2, 4))


@pytest.mark.parametrize("size", [4, 6, 8, 10])
def test_refiner_noise_reuses_the_aligned_patch_and_distinct_surrounding_values(size):
    fine_noise = torch.arange(2 * 24 * 24, dtype=torch.float32).reshape(2, 1, 24, 24) / 256 - 2
    fine_noise[0, 0, 4, 5] = 7
    noise = torch.nn.functional.pixel_unshuffle(fine_noise, 2)
    rows, columns = torch.tensor([4, 5]), torch.tensor([5, 6])
    packed = _extract_refiner_noise(noise, rows, columns, size)
    parent_size = size // 2
    window_size = 3 * parent_size
    border = (window_size - size) // 2
    assert packed.shape == (2, 9, parent_size, parent_size)
    for i, (row, column) in enumerate(zip(rows.tolist(), columns.tolist(), strict=True)):
        expected = fine_noise[i, 0, row:row + size, column:column + size].clamp(-5, 5)
        for channel, (dy, dx) in zip((0, 2, 6, 8), ((0, 0), (0, 1), (1, 0), (1, 1)), strict=True):
            torch.testing.assert_close(packed[i, channel], expected[dy::2, dx::2], rtol=0, atol=0)
        top, left = row - border, column - border
        window = fine_noise[i, 0, top:top + window_size, left:left + window_size].clamp(-5, 5)
        torch.testing.assert_close(packed[i].flatten().sort().values, window.flatten().sort().values, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("score_case", ["violation", "satisfied", "no_eligible"])
def test_refiner_interpolation_preserves_block_means_and_trains_only_neighbor_scores(device, score_case):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA host required")
    fit = AsinhFit(vs=1.5, vh=3.0, stddev=1.0, peak=5.0)
    refiner = PatchRefiner(z_level=1).to(device).eval().requires_grad_(False)
    stage, _, _, critic, _ = make_stage(
        device=device, structure_fit=fit, critic_interpolation_loss_weight=0.5, refiner=refiner,
    )
    fake = (torch.arange(48., device=device).reshape(3, 1, 4, 4) / 16).requires_grad_()
    means = fake.mean(dim=(2, 3), keepdim=True)
    fake_scores = fake.new_tensor([[4., -4.], [2., 4.], [1., 1.]], requires_grad=True)
    first_refined = [-4., 4.] if score_case == "no_eligible" else [-4., 6.]
    refined_scores = fake.new_tensor([first_refined, [9., -5.], [2., 0.]], requires_grad=True)
    neighbors = [[4., 0.], [-4., 2.]] if score_case == "satisfied" else [[-4., 2.], [4., 0.]]
    neighbor_scores = fake.new_tensor(neighbors, requires_grad=True)
    parents = torch.nn.functional.avg_pool2d(fake.detach(), 2)
    refiner_noise = torch.arange(3 * 9 * 2 * 2, device=device, dtype=fake.dtype).reshape(3, 9, 2, 2)

    def refine(model, patches, *, noise):
        assert model is refiner and not torch.is_grad_enabled()
        assert noise is refiner_noise
        torch.testing.assert_close(patches, parents)
        return patches.repeat_interleave(2, -2).repeat_interleave(2, -1)

    def score(detail, mean_context):
        if not torch.is_grad_enabled():
            torch.testing.assert_close(detail, fit.transform(refine(refiner, parents, noise=refiner_noise) - means))
            torch.testing.assert_close(mean_context, means.flatten(1))
            return refined_scores
        about_fake = 0.25 * (parents[:1].repeat_interleave(2, -2).repeat_interleave(2, -1) - fake[:1])
        toward, away = fake[:1] + about_fake, fake[:1] - about_fake
        torch.testing.assert_close(detail, fit.transform(torch.cat((toward, away)) - means[:1]))
        torch.testing.assert_close(mean_context, means[:1].flatten(1).repeat(2, 1))
        linear = torch.sinh(detail / fit.vs) / fit.vh + means[:1]
        torch.testing.assert_close(torch.nn.functional.avg_pool2d(linear, 2), parents[:1].expand(2, -1, -1, -1))
        assert not detail.requires_grad and not mean_context.requires_grad
        return neighbor_scores

    with (
        patch("terrain_higan.projects.zn_map_upscaler.stages.frozen_refinement", side_effect=refine) as refine_frozen,
        patch.object(torch, "rand_like", return_value=fake.new_tensor([0.25])),
        patch.object(critic, "forward", side_effect=score) as score_patch,
    ):
        loss, changes = stage._refiner_interpolation_loss(fake, means, fake_scores, refiner_noise)
    refine_frozen.assert_called_once()
    if score_case == "no_eligible":
        score_patch.assert_called_once()
        torch.testing.assert_close(changes.refiner, fake.new_tensor([0., -1., 0.]))
        assert changes.toward.numel() == changes.away.numel() == 0
        assert loss.item() == 0 and not loss.requires_grad
        return
    assert score_patch.call_count == 2
    torch.testing.assert_close(changes.refiner, fake.new_tensor([1., -1., 0.]))
    toward, away = (2., -1.) if score_case == "satisfied" else (-1., 2.)
    torch.testing.assert_close(changes.toward, fake.new_tensor([toward]))
    torch.testing.assert_close(changes.away, fake.new_tensor([away]))
    assert all(not delta.requires_grad for delta in (changes.refiner, changes.toward, changes.away))
    violated = score_case == "violation"
    torch.testing.assert_close(loss, fake.new_tensor(1.5 if violated else 0.))
    loss.backward()
    expected_grad = fake.new_tensor([[-0.25, -0.25], [0.25, 0.25]]) if violated else torch.zeros_like(neighbor_scores)
    torch.testing.assert_close(neighbor_scores.grad, expected_grad)
    assert all(value.grad is None for value in (fake, fake_scores, refined_scores))


def test_training_rejects_mismatched_real_and_fake_counts():
    stage, context, model, critic, probes = make_stage()
    context.step_data.real_patches = context.step_data.real_patches[:1]
    with pytest.raises(ValueError, match="shapes/counts"):
        stage.run(context)


def test_parent_mean_uses_calibrated_scale_for_flat_references():
    stage, context, _, _, _ = make_stage(parent_mean_loss_weight=0.2, residual_geometric_mean=0.25)
    data = context.step_data
    data.real_patches.fill_(0.25)
    stage.run(context)
    expected = torch.nn.functional.avg_pool2d(data.output_map, 2)
    torch.testing.assert_close(data.generator_parent_mean_loss, (expected / 0.25).square().mean())
    assert torch.isfinite(data.generator_loss)


def test_cli_keeps_explicit_counts_and_resolves_pdf_to_selected_level():
    from terrain_higan.projects.zn_map_upscaler import train
    with patch.object(torch.cuda, "is_available", return_value=True), patch.object(train, "train_zn_map_upscaler") as launch:
        train.main([
            "--z-level", "10", "--num-steps", "10", "--minimum-steps", "0",
            "--input-maps-per-batch", "8", "--patches-per-batch", "2",
            "--analysis-dir", "data/custom-stats",
            "--generator-hyperplane-loss-weight", "2.5", "--critic-center-loss-weight", "0.7",
            "--critic-l1-loss-weight", "0.02", "--critic-interpolation-loss-weight", "0.5",
            "--refiner-path", "models/refiner.pt",
        ])
    config = launch.call_args.args[0]
    assert config.patch_mean_pdf_path.name == "patch_mean_pdf.pt"
    assert str(config.patch_mean_pdf_path.parent) == "data/custom-stats/z10"
    assert (config.input_maps_per_batch, config.patches_per_batch) == (8, 2)
    assert (config.generator_hyperplane_loss_weight, config.critic_center_loss_weight, config.critic_l1_loss_weight) == (2.5, 0.7, 0.02)
    assert config.critic_interpolation_loss_weight == 0.5 and str(config.refiner_path) == "models/refiner.pt"


@pytest.mark.parametrize(("z_level", "refiner_zoom"), [(11, 11), (14, 14), (15, 14), (20, 14)])
def test_high_zoom_rejects_a_fabdem_refiner_override(tmp_path, z_level, refiner_zoom):
    model_dir = tmp_path / "models/zn_map_upscaler"
    fabdem_refiner = model_dir.parent / f"stochastic_patch_refiner/fabdem/z{refiner_zoom}/latest/generator.pt"
    with pytest.raises(ValueError, match=f"requires the z{refiner_zoom} main refiner"):
        ZnUpscalerConfig(z_level=z_level, model_dir=model_dir, refiner_path=fabdem_refiner, use_fabdem_references=False)


def test_cli_rejects_a_high_zoom_refiner_override(capsys):
    from terrain_higan.projects.zn_map_upscaler import train

    with patch.object(train, "train_zn_map_upscaler") as launch, pytest.raises(SystemExit) as error:
        train.main(["--z-level", "15", "--refiner-path", "models/alternate.pt"])
    assert error.value.code == 2
    assert "z15 requires the z14 main refiner" in capsys.readouterr().err
    launch.assert_not_called()


@pytest.mark.parametrize("field", [
    "generator_hyperplane_loss_weight", "critic_center_loss_weight", "critic_l1_loss_weight",
    "critic_interpolation_loss_weight",
])
def test_negative_objective_weights_are_rejected(field):
    with pytest.raises(ValueError):
        ZnUpscalerConfig(**{field: -1.})



def test_missing_reals_fail_before_input_analysis(tmp_path):
    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(device="cpu", model_dir=tmp_path / "models/zn_map_upscaler", analysis_dir=tmp_path,
                             base_dir=tmp_path / "dataset", critic_interpolation_loss_weight=0.0)
    config.patch_mean_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.patch_mean_pdf_path)
    config.base_dir.mkdir()
    error = FileNotFoundError
    with patch.object(train, "analyze_training_input_maps") as analyze, pytest.raises(error):
        train._train_and_save(config)
    analyze.assert_not_called()


@pytest.mark.parametrize(("z_level", "refiner_zoom"), [(11, 11), (15, 14)])
def test_missing_main_refiner_fails_before_calibration_even_without_interpolation(tmp_path, z_level, refiner_zoom):
    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(z_level=z_level, device="cpu", model_dir=tmp_path / "models/zn_map_upscaler",
                              analysis_dir=tmp_path / "stats", use_fabdem_references=False)
    root = config.model_dir.parent / "stochastic_patch_refiner"
    for alternative in (root / "z10", root / f"fabdem/z{refiner_zoom}"):
        checkpoint = alternative / "latest/generator.pt"
        save_generator(PatchRefiner(10 if alternative.name == "z10" else refiner_zoom), checkpoint,
                       normalization=asdict(load_elevation_normalization()))

    with (patch.object(train, "generate_patch_calibration") as calibrate,
          patch.object(train, "analyze_training_input_maps") as analyze,
          pytest.raises(FileNotFoundError, match=f"requires a trained z{refiner_zoom} main refiner") as error):
        train._train_and_save(config)
    assert str(config.refiner_path) in str(error.value)
    calibrate.assert_not_called()
    analyze.assert_not_called()


@pytest.mark.parametrize("z_level", [11, 20])
def test_high_zoom_uses_unblurred_refiner_references_and_logs_both_spectra(
    tmp_path, monkeypatch, z_level, write_calibration,
):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from terrain_higan.etopo.dct_scaling import dct_coefficients
    from terrain_higan.projects.zn_map_upscaler import stages, train

    class RecordingStage(ZnUpscalerTrainStage):
        def run(self, context):
            super().run(context)
            batches.append(context.step_data)

    batches = []

    config = ZnUpscalerConfig(
        z_level=z_level, device="cpu", num_steps=1, minimum_steps=0,
        model_dir=tmp_path / "models/zn_map_upscaler", maps_dir=tmp_path / "maps",
        analysis_dir=tmp_path / "stats", base_dir=tmp_path / "missing_shards",
        input_maps_per_batch=4, input_map_total_samples=4, patches_per_batch=2,
        log_every_steps=1, image_every_steps=1, critic_interpolation_loss_weight=0.5, use_fabdem_references=False,
        model_layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3",
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    config.input_map_source_dir.mkdir(parents=True)
    maps = np.random.default_rng(42).normal(0.2, 0.01, (4, 1, 20, 20)).astype(np.float32)
    np.save(config.input_map_source_dir / "maps_000000.npy", maps)
    write_calibration(config)
    save_generator(PatchRefiner(config.refiner_z_level), config.refiner_path,
                   normalization=asdict(load_elevation_normalization()))

    for name in ("PatchLoaderStage", "_discover_shards"):
        monkeypatch.setattr(train, name, Mock(side_effect=AssertionError(name)))
    monkeypatch.setattr(train, "DEFAULT_SAMPLE_SIZE", 12)
    checkpoint_type = train.BestWeightsCheckpoint
    monkeypatch.setattr(train, "BestWeightsCheckpoint",
                        lambda *args, **kwargs: checkpoint_type(*args, **(kwargs | {"start_step": 1})))
    monkeypatch.setattr(train, "_probe_model_save", Mock())
    monkeypatch.setattr(train, "ZnUpscalerLargeMapPreviewStage", Mock())
    monkeypatch.setattr(train, "save_zn_map_upscaler", Mock(return_value=(config.model_path, config.pt2_path, config.onnx_path)))
    materialize = Mock()
    monkeypatch.setattr(train, "materialize_trained_maps", materialize)
    with (patch.object(train, "ZnUpscalerTrainStage", wraps=RecordingStage) as stage,
          patch.object(stages, "frozen_refinement", wraps=frozen_refinement) as refine):
        train.train_zn_map_upscaler(config)
    options = stage.call_args.kwargs
    for name in ("model_optimizer", "critic_optimizer"):
        optimizer = options[name]
        assert optimizer.state and all(state["step"].item() == 1 for state in optimizer.state.values())
    assert isinstance(options["probes"], RandomHyperplanes)
    assert refine.call_count == 2
    reference_call, interpolation_call = refine.call_args_list
    assert reference_call.args[0] is interpolation_call.args[0] is options["refiner"]
    assert options["refiner"].z_level == min(z_level, 14)
    assert not options["refiner"].training and all(not parameter.requires_grad for parameter in options["refiner"].parameters())
    assert reference_call.args[1].shape == (2, 1, 5, 5)
    assert interpolation_call.kwargs["noise"].shape == (2, 9, 5, 5)
    calibration = load_patch_calibration(z_level, stats_dir=config.analysis_dir)
    assert calibration.range_patch_count == 12 and calibration.noise_std_m == 0
    settings = json.loads((config.model_run_dir / "training_config.json").read_text())
    assert settings["reference_source"] == "refiner"
    assert settings["refiner_z_level"] == min(z_level, 14)
    events = EventAccumulator(str(config.run_dir)).Reload()
    scalars = {tag: events.Scalars(tag)[0].value for tag in events.Tags()["scalars"]}
    assert scalars["loss/generator_hyperplane"] > 0
    assert scalars["loss/generator_parent_mean_mse"] > 0
    assert scalars["loss/generator_parent_mean_weighted"] == pytest.approx(
        scalars["loss/generator_parent_mean"] * config.generator_parent_mean_loss_weight,
    )
    assert "loss/critic_interpolation" in scalars
    changes = batches[0].interpolation_score_changes
    assert scalars["critic_interpolation/eligible_fraction"] == changes.toward.numel() / config.patches_per_batch
    for name, values in (("refiner", changes.refiner), ("toward", changes.toward), ("away", changes.away)):
        tag = f"critic_interpolation/{name}_delta"
        if values.numel():
            histogram = events.Histograms(tag)[0].histogram_value
            assert histogram.num == values.numel()
            assert histogram.sum == pytest.approx(values.double().sum().item())
        else:
            assert tag not in events.Tags()["histograms"]
    assert "features/high_frequency" not in scalars
    assert {"images/real_patches", "images/generated_patches"} <= set(events.Tags()["images"])
    for population, patches in (("real", batches[0].real_patches), ("generated", batches[0].generated_patches)):
        values = patches.squeeze(1).numpy().astype(np.float64)
        coefficients = dct_coefficients(values - values.mean(axis=(-2, -1), keepdims=True))
        expected = np.log(np.maximum(np.abs(coefficients), 1e-12)).mean(axis=0)
        tags = {f"dct/{population}/r{row}_c{column}": expected[row, column]
                for row in range(10) for column in range(10) if (row, column) != (0, 0)}
        assert {tag for tag in scalars if tag.startswith(f"dct/{population}/")} == tags.keys()
        assert {tag: scalars[tag] for tag in tags} == pytest.approx(tags, abs=1e-5)
    state = json.loads((config.model_run_dir / "training_state.json").read_text())
    assert state["export_parent_mean_mse"] == pytest.approx(scalars["loss/generator_parent_mean_mse"])
    materialize.assert_called_once_with(config, torch.device("cpu"))


@pytest.mark.parametrize("z_level", [11, 20])
@pytest.mark.parametrize("num_steps", [None, 25])
def test_high_zoom_cli_launches_training(z_level, num_steps):
    from terrain_higan.projects.zn_map_upscaler import train

    args = ["--z-level", str(z_level), "--device", "cuda:0"]
    if num_steps is not None:
        args.extend(["--num-steps", str(num_steps), "--minimum-steps", "0"])
    with patch.object(torch.cuda, "is_available", return_value=True), patch.object(train, "train_zn_map_upscaler") as launch:
        train.main(args)
    config = launch.call_args.args[0]
    expected = ZnUpscalerConfig(z_level=10) if num_steps is None else ZnUpscalerConfig(
        z_level=z_level, num_steps=num_steps, minimum_steps=0,
    )
    assert config.z_level == z_level
    assert config.use_fabdem_references == (z_level == 11)
    assert (config.num_steps, config.minimum_steps) == (expected.num_steps, expected.minimum_steps)
