"""Real reference selection preserves the upscaler's loss and gradient contracts."""

import json
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from terrain_higan.constants import ELEVATION_MEAN_M, ELEVATION_STD_M
from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.models.patch_critic import PatchCritic, CRITIC_LAYER_SPECS_BY_PATCH_SIZE
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.stages import ZnUpscalerStepData, ZnUpscalerTrainStage, ZnUpscalerTensorBoardStage
from terrain_higan.training import TrainingContext
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes
from terrain_higan.training.real_patches import SelectRealPatchesStage


class FieldModel(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.values = torch.nn.Parameter(torch.linspace(-0.1, 0.1, (size + 2)**2).reshape(1, 1, size + 2, size + 2))

    def clip_range_loss(self, real):
        return real.new_zeros(())

    def forward(self, inputs, noise):
        residuals = self.values.expand(len(inputs), -1, -1, -1)
        return torch.cat((residuals, (residuals + 0.4).clamp(0.38, 0.42)), dim=1)


def make_stage(z_level=1, critic=None, **weights):
    config = ZnUpscalerConfig(z_level=z_level)
    size = config.patch_size
    probes = PatchHyperplanes({
        "format_version": 1, "preprocessing": "asinh_patch_deviations", "z_level": z_level,
        "patch_shape": [1, size, size], "hyperplane_count": size * size,
        "directions": torch.eye(size * size), "projection_means": torch.zeros(size * size),
        "projection_stds": torch.ones(size * size), "patch_deviation_divisor": 0.1,
        "elevation_mean_m": ELEVATION_MEAN_M, "elevation_std_m": ELEVATION_STD_M,
    }, z_level=z_level, patch_size=size)
    model = FieldModel(size)
    critic = critic if critic is not None else PatchCritic("4/3 2/1")
    options = dict(hyperplane_loss_weight=1., residual_bounds_loss_weight=0., residual_block_mean_loss_weight=0.,
                   parent_mean_loss_weight=0., critic_center_loss_weight=1., critic_l1_loss_weight=0.01)
    options.update(weights)
    stage = ZnUpscalerTrainStage(
        model=model, critic=critic, probes=probes, z_level=z_level,
        model_optimizer=torch.optim.SGD(model.parameters(), lr=0.001),
        critic_optimizer=torch.optim.SGD(critic.parameters(), lr=0.001),
        patch_size=size, patches_per_batch=2, residual_limits=(-1., 1.), **options,
    )
    data = ZnUpscalerStepData()
    data.input_map = torch.zeros(2, 1, size // 2 + 9, size // 2 + 9)
    data.input_metric_patches = torch.zeros(2, 1, size // 2 + 1, size // 2 + 1)
    data.output_metric_rows = data.output_metric_columns = torch.zeros(2, dtype=torch.long)
    data.candidate_patches = torch.linspace(-0.3, 0.3, 8 * size * size).reshape(8, 1, size, size)
    context = TrainingContext(1, data)
    SelectRealPatchesStage(z_level=z_level, patch_mean_pdf=torch.tensor([[-1., 1.], [1., 1.]]),
                           patches_per_batch=2).run(context)
    return stage, context, model, critic, probes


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


def test_optimizer_updates_do_not_cross_model_or_real_target_boundaries():
    stage, context, model, critic, probes = make_stage()
    real = context.step_data.real_patches.requires_grad_()
    model_before = {key: value.clone() for key, value in model.state_dict().items()}
    critic_after = {}
    actual_step = stage._critic_optimizer.step

    def critic_step():
        assert all(parameter.grad is None for parameter in model.parameters())
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, model_before[key], rtol=0, atol=0)
        actual_step()
        critic_after.update({key: value.clone() for key, value in critic.state_dict().items()})

    forwards = []
    handle = critic.register_forward_pre_hook(lambda module, inputs: forwards.append((
        module.training, inputs[0].requires_grad, inputs[1].requires_grad,
    )))
    with patch.object(stage._critic_optimizer, "step", side_effect=critic_step):
        stage.run(context)
    handle.remove()
    assert forwards == [(True, False, False), (False, True, True)]
    for key, value in critic.state_dict().items():
        torch.testing.assert_close(value, critic_after[key], rtol=0, atol=0)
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
    assert config.patch_mean_pdf_path == tmp_path / f"z{z_level}_patch_mean_pdf.pt"
    assert config.hyperplanes_path == tmp_path / f"z{z_level}_patch_hyperplanes.pt"
    assert config.patch_generator_path == tmp_path / f"models/patch_generator_etopo/z{z_level}/latest/generator.pt"
    assert config.dataset_z_level == min(z_level, 10)
    assert config.critic_layer_specs == CRITIC_LAYER_SPECS_BY_PATCH_SIZE[config.patch_size]


@pytest.mark.parametrize("z_level", [1, 11, 20])
@pytest.mark.parametrize("source", ["real", "frozen"])
def test_training_reference_sources_only_require_their_own_artifacts(tmp_path, z_level, source):
    from terrain_higan.etopo.analyze_patches import fit_patch_hyperplanes
    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(
        z_level=z_level, device="cpu", num_steps=2, minimum_steps=0, patches_per_batch=2,
        input_maps_per_batch=4, input_map_total_samples=4, model_dir=tmp_path / "models/zn_map_upscaler",
        maps_dir=tmp_path / "maps", analysis_dir=tmp_path, base_dir=tmp_path / "dataset",
        reference_source=source,
        model_layer_specs="8/3 c8/k3/d2 shuffle/2 4/3 2/3 1/1",
        generator_hyperplane_loss_weight=0.2, generator_residual_bounds_loss_weight=0.3,
        generator_residual_block_mean_loss_weight=0.4, generator_parent_mean_loss_weight=0.5,
        critic_center_loss_weight=0.6, critic_l1_loss_weight=0.02,
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    size = config.patch_size
    artifact = fit_patch_hyperplanes(torch.randn(16, 1, size, size) * 0.1, z_level, count=4)
    torch.save(artifact, config.hyperplanes_path)
    shard = config.base_dir / f"z{config.dataset_z_level}" / f"{size}x{size}" / "shard-000000"
    if source == "real":
        torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.patch_mean_pdf_path)
        shard.parent.mkdir(parents=True)
        np.linspace(-3000., -1000., 4 * size * size, dtype=np.float32).tofile(shard)
    else:
        from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
        from terrain_higan.projects.patch_generator_etopo.export import save_generator_checkpoint

        reference = PatchGenerator(z_level=z_level, patch_size=size,
                                   patch_deviation_divisor=artifact["patch_deviation_divisor"])
        save_generator_checkpoint(reference, config.patch_generator_path, z_level=z_level)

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
                torch.from_numpy(np.fromfile(shard, dtype=np.float32)).reshape(4, 1, size, size),
            )

    def analyze(config, device):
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
    if source == "real":
        assert load.call_args.kwargs["z_level"] == min(z_level, 10)
        assert load.call_args.kwargs["patches_per_batch"] == config.input_maps_per_batch
    else:
        load.assert_not_called()
        assert not config.base_dir.exists() and not config.patch_mean_pdf_path.exists()
    recorded = json.loads((config.model_run_dir / "training_config.json").read_text())
    assert recorded["base_dir"] == str(config.base_dir.resolve())
    assert recorded["patch_mean_pdf_path"] == str(config.patch_mean_pdf_path.resolve())
    assert recorded["reference_source"] == source
    assert recorded["model_layer_specs"] == config.model_layer_specs
    assert recorded["sin_cos_frequencies"] == list(config.sin_cos_frequencies)
    assert train_stage.call_args.kwargs["model"].layer_specs == config.model_layer_specs
    for stage_name, config_name in (
        ("hyperplane_loss_weight", "generator_hyperplane_loss_weight"),
        ("residual_bounds_loss_weight", "generator_residual_bounds_loss_weight"),
        ("residual_block_mean_loss_weight", "generator_residual_block_mean_loss_weight"),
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
            "--generator-hyperplane-loss-weight", "2.5", "--critic-center-loss-weight", "0.7",
            "--critic-l1-loss-weight", "0.02",
        ])
    config = launch.call_args.args[0]
    assert config.patch_mean_pdf_path.name == "z20_patch_mean_pdf.pt"
    assert config.hyperplanes_path.name == "z20_patch_hyperplanes.pt"
    assert config.reference_source == "real" and str(config.patch_generator_path) == "models/custom.pt"
    assert (config.input_maps_per_batch, config.patches_per_batch) == (8, 2)
    assert (config.generator_hyperplane_loss_weight, config.critic_center_loss_weight, config.critic_l1_loss_weight) == (2.5, 0.7, 0.02)


@pytest.mark.parametrize("field", ["generator_hyperplane_loss_weight", "critic_center_loss_weight", "critic_l1_loss_weight"])
def test_negative_objective_weights_are_rejected(field):
    with pytest.raises(ValueError):
        ZnUpscalerConfig(**{field: -1.})


@pytest.mark.parametrize("mismatch", ["missing_shards", "probe_level", "probe_shape"])
def test_missing_reals_or_wrong_calibration_fail_before_input_analysis(tmp_path, mismatch):
    from terrain_higan.etopo.analyze_patches import fit_patch_hyperplanes
    from terrain_higan.projects.zn_map_upscaler import train

    config = ZnUpscalerConfig(device="cpu", model_dir=tmp_path / "models/zn_map_upscaler", analysis_dir=tmp_path,
                             base_dir=tmp_path / "dataset", reference_source="real")
    artifact = fit_patch_hyperplanes(torch.randn(16, 1, 4, 4), 1, count=4)
    if mismatch == "probe_level":
        artifact["z_level"] = 2
    if mismatch == "probe_shape":
        artifact["patch_shape"] = [1, 6, 6]
    torch.save(artifact, config.hyperplanes_path)
    torch.save(torch.tensor([[-1., 1.], [1., 1.]]), config.patch_mean_pdf_path)
    config.base_dir.mkdir()
    error = FileNotFoundError if mismatch == "missing_shards" else ValueError
    with patch.object(train, "analyze_training_input_maps") as analyze, pytest.raises(error):
        train._train_and_save(config)
    analyze.assert_not_called()
