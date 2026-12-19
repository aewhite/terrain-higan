"""Real reference selection preserves the upscaler's loss and gradient contracts."""

from dataclasses import asdict
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.models.patch_critic import CriticPatchFeatures, PatchCritic
from terrain_higan.projects.zn_map_upscaler.config import CRITIC_LAYER_SPECS_BY_PATCH_SIZE, ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.stages import (
    ZnUpscalerStepData, ZnUpscalerTrainStage, ZnUpscalerTensorBoardStage,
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
    probes = RandomHyperplanes(patch_size=size, channels=5).to(device)
    model = FieldModel(size).to(device)
    critic = (critic if critic is not None else PatchCritic("c4/k3 c2/k1")).to(device)
    options = dict(hyperplane_loss_weight=1.,
                   parent_mean_loss_weight=0., critic_center_loss_weight=1., critic_l1_loss_weight=0.01)
    options.update(weights)
    stage = ZnUpscalerTrainStage(
        model=model, critic=critic, probes=probes,
        patch_features=CriticPatchFeatures(0.25).to(device),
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


@pytest.mark.parametrize("z_level", [1, 3, 5, 10, 11, 20])
def test_selected_reals_are_unchanged_by_training_and_have_matching_counts(z_level):
    stage, context, model, critic, probes = make_stage(z_level)
    expected = context.step_data.real_patches.clone()
    stage.run(context)
    data = context.step_data
    torch.testing.assert_close(data.real_patches, expected, rtol=0, atol=0)
    assert data.real_patches.shape == data.generated_patches.shape
    assert data.real_critic_features.shape == (len(expected), 5, *expected.shape[-2:])
    torch.testing.assert_close(data.real_critic_features[:, :1], expected)
    assert not data.real_patches.requires_grad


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
        module.training, len(inputs), inputs[0].requires_grad,
    )))
    with (patch.object(stage._model_optimizer, "step", side_effect=model_step),
          patch.object(stage._critic_optimizer, "step", side_effect=critic_step)):
        stage.run(context)
    handle.remove()
    assert forwards == [(True, 1, True)]
    assert all(parameter.grad is None for parameter in (*model.parameters(), *critic.parameters()))
    assert any(not torch.equal(value, model_before[key]) for key, value in model.named_parameters())
    assert real.grad is None


@pytest.mark.parametrize("channel, row, column", [(0, 0, 0), (1, 1, 0)])
def test_generator_receives_adversarial_gradients_through_elevation_and_differences(channel, row, column):
    class SingleInputCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, features):
            return self.scale * features[:, channel:channel + 1, row, column]

    stage, context, model, critic, probes = make_stage(
        critic=SingleInputCritic(), hyperplane_loss_weight=0.,
    )
    with torch.no_grad():
        model.values.mul_(0.1)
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
    if z_level >= 11:
        assert config.fabdem_reference_z_level == min(z_level, 14)
        assert config.uses_coarser_fabdem_references == (z_level > 14)
    assert config.use_fabdem_references == (z_level >= 11)
    assert (config.critic_interpolation_loss_weight > 0) == config.use_fabdem_references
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
        adam_betas=(0.5, 0.9),
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    size = config.patch_size
    shard = config.base_dir / f"z{z_level}" / f"{size}x{size}" / "shard-000000"
    calibration = write_calibration(config)
    if z_level == 10:
        (config.analysis_dir / "z10/calibration.json").unlink()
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
        patch.object(train, "probe_model_export"),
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
    assert kwargs["interpolation_targets"] is None
    assert kwargs["patch_features"].divisor.item() == pytest.approx(calibration.critic_difference_asinh_divisor)
    assert kwargs["residual_geometric_mean"] == calibration.residual_geometric_mean
    model = kwargs["model"]
    assert model.output_response.vs.item() == pytest.approx(calibration.residual_asinh_fit.vs)
    assert model.output_response.vh.item() == pytest.approx(calibration.residual_asinh_fit.vh)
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


def test_critic_and_hyperplanes_receive_same_elevation_and_differences():
    stage, context, _, critic, probes = make_stage()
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
    (features,), = critic_inputs
    patches = torch.cat((data.real_patches, data.generated_patches))
    torch.testing.assert_close(features, stage._patch_features(patches))
    generated, real = probe_inputs
    torch.testing.assert_close(features, torch.cat((real, generated)), rtol=0, atol=0)
    torch.testing.assert_close(features, torch.cat((data.real_critic_features, data.generated_critic_features)), rtol=0, atol=0)
    assert torch.isfinite(data.generator_loss)


def test_critic_can_score_elevation_with_identical_differences():
    critic = PatchCritic("c1/k1")
    first = critic.network[0]
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        first.weight[:, 0].fill_(1.0)
    elevations = torch.tensor([-1.0, 2.0]).reshape(2, 1, 1, 1).expand(2, 1, 2, 2)
    torch.testing.assert_close(critic(CriticPatchFeatures(0.25)(elevations)), elevations.flatten(1))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("score_case", ["violation", "satisfied", "no_eligible"])
def test_critic_interpolation_trains_only_neighbor_scores(device, score_case):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA host required")
    stage, _, _, critic, _ = make_stage(device=device)
    fake = (torch.arange(48., device=device).reshape(3, 1, 4, 4) / 16).requires_grad_()
    fake_scores = fake.new_tensor([[4., -4.], [2., 4.], [1., 1.]], requires_grad=True)
    first_target = [-4., 4.] if score_case == "no_eligible" else [-4., 6.]
    target_scores = fake.new_tensor([first_target, [9., -5.], [2., 0.]], requires_grad=True)
    neighbors = [[4., 0.], [-4., 2.]] if score_case == "satisfied" else [[-4., 2.], [4., 0.]]
    neighbor_scores = fake.new_tensor(neighbors, requires_grad=True)
    targets = fake.detach().flip(-1).requires_grad_()

    def score(features):
        if not torch.is_grad_enabled():
            torch.testing.assert_close(features, stage._patch_features(targets))
            return target_scores
        endpoint = fake.detach()[:1]
        about_fake = 0.25 * (targets.detach()[:1] - endpoint)
        toward, away = endpoint + about_fake, endpoint - about_fake
        torch.testing.assert_close(features, stage._patch_features(torch.cat((toward, away))))
        assert not features.requires_grad
        return neighbor_scores

    with (
        patch.object(torch, "rand_like", return_value=fake.new_tensor([0.25])),
        patch.object(critic, "forward", side_effect=score) as score_patch,
    ):
        loss, changes = stage._critic_interpolation_loss(fake, fake_scores, targets)
    if score_case == "no_eligible":
        score_patch.assert_called_once()
        torch.testing.assert_close(changes.target, fake.new_tensor([0., -1., 0.]))
        assert changes.toward.numel() == changes.away.numel() == 0
        assert loss.item() == 0 and not loss.requires_grad
        return
    assert score_patch.call_count == 2
    torch.testing.assert_close(changes.target, fake.new_tensor([1., -1., 0.]))
    toward, away = (2., -1.) if score_case == "satisfied" else (-1., 2.)
    torch.testing.assert_close(changes.toward, fake.new_tensor([toward]))
    torch.testing.assert_close(changes.away, fake.new_tensor([away]))
    assert all(not delta.requires_grad for delta in (changes.target, changes.toward, changes.away))
    violated = score_case == "violation"
    torch.testing.assert_close(loss, fake.new_tensor(1.5 if violated else 0.))
    loss.backward()
    expected_grad = fake.new_tensor([[-0.25, -0.25], [0.25, 0.25]]) if violated else torch.zeros_like(neighbor_scores)
    torch.testing.assert_close(neighbor_scores.grad, expected_grad)
    assert all(value.grad is None for value in (fake, fake_scores, targets, target_scores))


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
            "--critic-l1-loss-weight", "0.02",
        ])
    config = launch.call_args.args[0]
    assert config.patch_mean_pdf_path.name == "patch_mean_pdf.pt"
    assert str(config.patch_mean_pdf_path.parent) == "data/custom-stats/z10"
    assert (config.input_maps_per_batch, config.patches_per_batch) == (8, 2)
    assert (config.generator_hyperplane_loss_weight, config.critic_center_loss_weight, config.critic_l1_loss_weight) == (2.5, 0.7, 0.02)


def test_etopo_upscaler_rejects_critic_interpolation():
    with pytest.raises(ValueError, match="Upscaler critic interpolation is available at z11–z20"):
        ZnUpscalerConfig(z_level=10, critic_interpolation_loss_weight=0.5)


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
    assert config.use_fabdem_references
    assert (config.num_steps, config.minimum_steps) == (expected.num_steps, expected.minimum_steps)
