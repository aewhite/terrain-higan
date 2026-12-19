from terrain_higan.dataset_stats import TERRAIN_STATS
"""Z0 stopping honors OR across critic, adversarial, and elevation trends."""

import json
from unittest.mock import Mock, patch

import pytest
import torch

from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
from terrain_higan.projects.z0_generator.stages import Z0GeneratorLossTrendStage, Z0GeneratorStepData
from terrain_higan.training import TrainingLoop


def run_windows(windows, *, minimum=0, cap=None, elevation_percent=1.0):
    trend = Z0GeneratorLossTrendStage(2, minimum_steps=minimum,
                                     elevation_min_improvement_percent=elevation_percent)
    values = [window for window in windows for _ in range(2)]

    class Feed:
        def run(self, context):
            for name, value in zip(("discriminator_loss", "generator_adversarial_loss",
                                    "generator_elevation_loss", "generator_hyperplane_loss"),
                                   values[context.step_number - 1]):
                setattr(context.step_data, name, torch.tensor(value, dtype=torch.float64))

    loop = TrainingLoop([Feed(), trend], Z0GeneratorStepData, len(values) if cap is None else cap)
    with patch("builtins.print"):
        loop.run(should_continue=trend.should_continue)
    return loop.context.step_number


@pytest.mark.parametrize("improving", [
    (2., 2., 2., 2.),  # Critic alone improves.
    (0., 0., 2., 2.),  # Adversarial alone improves.
    (0., 2., 0., 2.),  # Elevation alone improves.
])
def test_any_requested_trend_can_extend_training(improving):
    # Continue after the second window; stop when the third window is flat.
    assert run_windows([(1., 1., 1., 1.), improving, improving]) == 6


@pytest.mark.parametrize("second", [(1., 1., 1., 0.), (0., 2., 2., 0.)])
def test_flat_or_worse_monitored_losses_stop_even_if_hyperplanes_improve(second):
    assert run_windows([(1., 1., 1., 1.), second, second]) == 4


def test_minimum_and_complete_window_requirement():
    flat = [(1., 1., 1., 1.)] * 6
    assert run_windows(flat, minimum=5) == 6
    assert run_windows(flat, minimum=1) == 4
    assert run_windows(flat, minimum=8) == 8


@pytest.mark.parametrize("cap", [1, 3, 5, 9])
def test_cap_applies_even_when_loss_keeps_improving(cap):
    improving = [(float(index), 1., 1., 1.) for index in range(6)]
    assert run_windows(improving, cap=cap) == cap


def test_cli_and_invalid_stopping_configuration():
    from terrain_higan.projects.z0_generator import train
    with patch.object(train, "train_z0_generator") as launch:
        train.main([
            "--num-steps", "100", "--minimum-steps", "20", "--loss-lookback-steps", "10",
            "--elevation-min-improvement-percent", "2.5",
        ])
    config = launch.call_args.kwargs["config"]
    assert (config.num_steps, config.minimum_steps, config.loss_lookback_steps) == (100, 20, 10)
    assert config.elevation_min_improvement_percent == 2.5
    for options in ({"minimum_steps": -1}, {"minimum_steps": 21, "num_steps": 20}, {"loss_lookback_steps": 0}):
        with pytest.raises(ValueError):
            Z0GeneratorConfig(**options)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host required")
def test_trainer_early_stops_and_exports_completed_run(tmp_path):
    from terrain_higan.projects.z0_generator import train

    config = Z0GeneratorConfig(
        device="cuda:0", generated_size=48, num_steps=10, minimum_steps=4, loss_lookback_steps=2,
        model_dir=tmp_path / "models", run_dir=tmp_path / "runs/z0_test",
        base_dir=tmp_path / "dataset", patch_mean_pdf_path=tmp_path / "pdf.pt",
    )
    config.patch_mean_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor([[-1., 0., 1.], [1., 1., 1.]]), config.patch_mean_pdf_path)
    shard = config.base_dir / "z0/3x3/shard-000000"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(bytes(3 * 3 * 4))

    class ConstantLosses:
        def run(self, context):
            for name in ("discriminator_loss", "generator_adversarial_loss", "generator_elevation_loss"):
                setattr(context.step_data, name, torch.tensor(1., device=config.device))

    paths = (config.state_dict_path, config.pt2_path, config.onnx_path, config.metadata_path)
    with (
        patch.object(train, "probe_model_export") as probe,
        patch("terrain_higan.projects.z0_generator.train.PatchLoaderStage") as loader,
        patch("terrain_higan.projects.z0_generator.train.SelectRealPatchesStage"),
        patch("terrain_higan.projects.z0_generator.train.GANTrainStage", return_value=ConstantLosses()),
        patch("terrain_higan.projects.z0_generator.train.TensorBoardLogStage"),
        patch("terrain_higan.projects.z0_generator.train.export_z0_generator", return_value=paths) as export,
        patch.object(train, "materialize_trained_z0_maps") as materialize,
        patch("builtins.print"),
    ):
        train.train_z0_generator(input_map_config=Mock(), config=config)
    state = json.loads((config.model_run_dir / "training_state.json").read_text())
    assert state == {"steps": 4, "stopped_early": True, "export_step": 4, "export_elevation_loss": None}
    loader.assert_called_once()
    assert loader.call_args.kwargs["base_dir"] == config.base_dir.resolve()
    probe.assert_called_once()
    export.assert_called_once()
    materialize.assert_called_once()


@pytest.mark.parametrize("current, percent, expected_steps", [
    (99.5, 1., 4),  # Half a percent is insufficient.
    (99., 1., 6),   # Exactly one percent qualifies.
    (98., 1., 6),
    (99., 2., 4),   # The threshold is configurable.
    (99.9, 0., 6),  # Zero threshold restores any strict improvement.
    (100., 0., 4),  # A flat window never qualifies.
    (101., 1., 4),
])
def test_elevation_requires_configured_percentage(current, percent, expected_steps):
    before = (1., 1., 100., 1.)
    after = (1., 1., current, 1.)
    assert run_windows([before, after, after], elevation_percent=percent) == expected_steps


@pytest.mark.parametrize("scale", [1e-8, 1., 1e6])
def test_elevation_percentage_is_relative_to_previous_window(scale):
    before = (1., 1., scale, 1.)
    insufficient = (1., 1., scale * 0.995, 1.)
    sufficient = (1., 1., scale * 0.98, 1.)
    assert run_windows([before, insufficient, insufficient]) == 4
    assert run_windows([before, sufficient, sufficient]) == 6


def test_zero_elevation_does_not_extend_training_and_small_other_improvements_still_do():
    flat_zero = (1., 1., 0., 1.)
    assert run_windows([flat_zero] * 3) == 4
    before = (1., 1., 100., 1.)
    for after in ((1.00001, 1., 99.9, 1.), (1., 0.99999, 99.9, 1.)):
        assert run_windows([before, after, after]) == 6


@pytest.mark.parametrize("percent", [-1., 101., float("nan"), float("inf")])
def test_invalid_elevation_percentage_is_rejected(percent):
    with pytest.raises(ValueError, match="elevation_min_improvement_percent"):
        Z0GeneratorConfig(elevation_min_improvement_percent=percent)
    with pytest.raises(ValueError, match="elevation_min_improvement_percent"):
        Z0GeneratorLossTrendStage(elevation_min_improvement_percent=percent)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host required")
def test_z0_exports_best_batch_weights_between_window_edges(tmp_path, monkeypatch):
    from safetensors.torch import load_file
    from terrain_higan.projects.z0_generator import train

    config = Z0GeneratorConfig(
        device="cuda:0", num_steps=30_004, minimum_steps=30_000,
        model_dir=tmp_path / "models", run_dir=tmp_path / "runs/z0_test",
        base_dir=tmp_path, patch_mean_pdf_path=tmp_path / "pdf.pt",
    )
    config.patch_mean_pdf_path.touch()
    for name in ("probe_model_export", "PatchLoaderStage",
                 "SelectRealPatchesStage", "TensorBoardLogStage", "materialize_trained_z0_maps"):
        monkeypatch.setattr(train, name, Mock())
    shard = config.base_dir / "z0/3x3/shard-0000"
    shard.parent.mkdir(parents=True)
    torch.arange(18, dtype=torch.float32).numpy().tofile(shard)
    monkeypatch.setattr(train, "load_patch_mean_pdf", lambda *args, **kwargs: torch.ones(2, 2))
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(train, "Z0Generator", lambda: model)
    original_loop = train.TrainingLoop

    def loop_near_eligibility(**kwargs):
        loop = original_loop(**kwargs)
        loop.context.step_number = 29_999
        return loop

    monkeypatch.setattr(train, "TrainingLoop", loop_near_eligibility)

    def scored_stage(checkpoint, generator, **kwargs):
        class Stage:
            def run(self, context):
                step = context.step_number
                with torch.no_grad():
                    generator.weight.fill_(step)
                score = torch.tensor({30_000: 100., 30_001: 95., 30_002: 94., 30_003: 96., 30_004: 97.}[step])
                checkpoint.consider(step, score)
                # Emulate the update after the forward-pass checkpoint.
                with torch.no_grad():
                    generator.weight.add_(1)
                for name in ("discriminator_loss", "generator_adversarial_loss", "generator_elevation_loss"):
                    setattr(context.step_data, name, score)
        return Stage()

    monkeypatch.setattr(train, "GANTrainStage", scored_stage)
    exported = Mock(return_value=(config.state_dict_path, config.pt2_path, config.onnx_path, config.metadata_path))
    monkeypatch.setattr(train, "export_z0_generator", exported)
    train.train_z0_generator(config=config)
    assert exported.call_args.args[0].weight.item() == 30_002
    assert load_file(config.model_run_dir / "best_generator.safetensors")["weight"].item() == 30_002
    assert [p.name for p in sorted((config.model_run_dir / "checkpoints").glob("*.safetensors"))] == [
        "generator_step_030000.safetensors", "generator_step_030001.safetensors",
    ]
    state = json.loads((config.model_run_dir / "training_state.json").read_text())
    saved_config = json.loads((config.model_run_dir / "training_config.json").read_text())
    assert saved_config["critic_difference_asinh_divisor"] > 0
    assert state["export_step"] == 30_002 and state["export_elevation_loss"] == 94.
    train.materialize_trained_z0_maps.assert_called_once()
