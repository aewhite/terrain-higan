import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors import safe_open

from terrain_higan.projects.zn_map_upscaler import train
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.profiling import run_training_loop
from terrain_higan.projects.zn_map_upscaler.save import load_zn_map_upscaler
from terrain_higan.projects.zn_map_upscaler.stages import (
    ZnUpscalerLossTrendStage,
    ZnUpscalerStepData,
)
from terrain_higan.training import TrainingLoop


class LossStage:
    def __init__(self, losses):
        self._losses = losses

    def run(self, context):
        hyperplane, parent_mean = self._losses[context.step_number - 1]
        context.step_data.generator_hyperplane_loss = torch.tensor(hyperplane, requires_grad=True)
        context.step_data.generator_parent_mean_loss = torch.tensor(parent_mean, requires_grad=True)


@pytest.mark.parametrize("z_level", [1, 2, 3])
def test_training_exports_absolute_best_and_archives_qualifying_checkpoints(tmp_path, monkeypatch, write_calibration, z_level):
    config = ZnUpscalerConfig(
        device="cpu", num_steps=50_009, minimum_steps=50_009, loss_lookback_steps=10_000,
        z_level=z_level,
        model_dir=tmp_path / "models", base_dir=tmp_path, analysis_dir=tmp_path, patch_mean_pdf_path=tmp_path / "pdf.pt",
        model_layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3",
    )
    object.__setattr__(config, "run_dir", tmp_path / "run")
    config.run_dir.mkdir()
    config.patch_mean_pdf_path.touch()
    for name in (
        "_discover_shards", "probe_model_export", "analyze_training_input_maps",
        "SummaryWriter", "MaterializedInputMapStage", "PatchLoaderStage", "SelectRealPatchesStage",
        "ZnUpscalerTensorBoardStage", "ZnUpscalerLargeMapPreviewStage", "materialize_trained_maps",
    ):
        monkeypatch.setattr(train, name, Mock())
    write_calibration(config)
    monkeypatch.setattr(train, "load_patch_mean_pdf", lambda *args, **kwargs: torch.ones(2, 2))
    # The first two steps are too early. Later scores include one exactly at
    # the 5% threshold, smaller gains, and a non-finite score.
    scores = (10., 20., 100., 97., 95., float("nan"), 94., 90., 89., 98., 89., 89.)

    def train_stage(model, checkpoint, **kwargs):
        class Stage:
            def run(self, context):
                step = context.step_number
                context.step_data.generator_hyperplane_loss = torch.tensor(1.)
                parent_mse = torch.tensor(scores[step - 49_998])
                context.step_data.generator_parent_mean_loss = parent_mse
                with torch.no_grad():
                    model._network[-1].bias.fill_(step - 50_000)
                checkpoint.consider(step, parent_mse)

        return Stage()

    def run_from_near_checkpoint(loop, config, **kwargs):
        train.probe_model_export.assert_called_once()
        loop.context.step_number = 49_997
        run_training_loop(loop, config, **kwargs)

    saved_steps = []
    save_checkpoint = train.save_zn_map_upscaler_checkpoint

    def record_checkpoint(model, path, step, score):
        save_checkpoint(model, path, step, score)
        saved_steps.append((step, score))

    monkeypatch.setattr(train, "ZnUpscalerTrainStage", train_stage)
    monkeypatch.setattr(train, "run_training_loop", run_from_near_checkpoint)
    monkeypatch.setattr(train, "save_zn_map_upscaler_checkpoint", record_checkpoint)
    export = Mock(return_value=(config.model_path, config.pt2_path, config.onnx_path))
    monkeypatch.setattr(train, "save_zn_map_upscaler", export)

    train.train_zn_map_upscaler(config)

    assert saved_steps == [(50_000, 100.), (50_001, 97.), (50_002, 95.), (50_004, 94.), (50_005, 90.), (50_006, 89.)]
    assert sorted(path.name for path in (config.model_run_dir / "checkpoints").glob("*.safetensors")) == [
        "generator_step_050000.safetensors", "generator_step_050002.safetensors", "generator_step_050005.safetensors",
    ]
    export.assert_called_once()
    exported_model = export.call_args.args[0]
    snapshot_path = config.model_run_dir / "best_generator.safetensors"
    snapshot = load_zn_map_upscaler(snapshot_path)
    assert snapshot._network[-1].bias.item() == 6.
    with safe_open(snapshot_path, framework="pt") as checkpoint_file:
        metadata = checkpoint_file.metadata()
    assert int(metadata["step"]) == 50_006
    assert float(metadata["parent_mean_mse"]) == 89.
    for name, saved_tensor in snapshot.state_dict().items():
        torch.testing.assert_close(exported_model.state_dict()[name], saved_tensor, rtol=0, atol=0)
    state = json.loads((config.model_run_dir / "training_state.json").read_text())
    assert state == {"steps": 50_009, "stopped_early": False, "export_step": 50_006, "export_parent_mean_mse": 89.}
    train.materialize_trained_maps.assert_called_once()


class ZnUpscalerLossTrendTest(unittest.TestCase):
    def run_losses(self, losses, lookback_steps=4, minimum_steps=0):
        trend = ZnUpscalerLossTrendStage(
            lookback_steps, minimum_steps=minimum_steps,
        )
        loop = TrainingLoop([LossStage(losses), trend], ZnUpscalerStepData, len(losses))
        config = ZnUpscalerConfig(
            num_steps=len(losses), loss_lookback_steps=lookback_steps,
            minimum_steps=minimum_steps,
        )
        with patch("builtins.print"):
            run_training_loop(loop, config, should_continue=trend.should_continue)
        return loop, trend

    def test_either_improvement_keeps_training(self):
        for second_window in ((0.0, 2.0), (0.0, 0.0), (2.0, 0.0)):
            with self.subTest(second_window=second_window):
                losses = [(1.0, 1.0)] * 4 + [second_window] * 4 + [(1.0, 1.0)]
                loop, trend = self.run_losses(losses)
                self.assertEqual(loop.context.step_number, 9)
                self.assertTrue(trend.should_continue(loop.context))

    def test_neither_improvement_stops_at_window_boundary(self):
        for second_window in ((1.0, 1.0), (2.0, 2.0), (1.0, 2.0), (2.0, 1.0)):
            with self.subTest(second_window=second_window):
                loop, trend = self.run_losses(
                    [(1.0, 1.0)] * 4 + [second_window] * 4 + [(2.0, 0.0)] * 4,
                )
                self.assertEqual(loop.context.step_number, 8)
                self.assertFalse(trend.should_continue(loop.context))

    def test_noisy_window_means_override_last_step_direction(self):
        loop, trend = self.run_losses(
            [(1.0, 1.0)] * 4
            + [(2.0, 2.0)] * 3 + [(0.0, 0.0)]
            + [(0.0, 0.0)],
        )
        self.assertEqual(loop.context.step_number, 8)
        self.assertFalse(trend.should_continue(loop.context))

    def test_each_loss_compares_to_its_own_best_completed_window(self):
        losses = [(1.0, 3.0)] * 4 + [(3.0, 1.0)] * 4 + [(2.0, 2.0)] * 4
        loop, trend = self.run_losses(losses + [(0.0, 0.0)] * 4)
        self.assertEqual(loop.context.step_number, 12)
        self.assertFalse(trend.should_continue(loop.context))
        self.assertTrue(all(not total.requires_grad for total in trend._sums.values()))

    def test_warmup_partial_windows_and_hard_cap(self):
        for step_count in (1, 4, 7):
            with self.subTest(step_count=step_count):
                loop, trend = self.run_losses([(1.0, 1.0)] * step_count)
                self.assertEqual(loop.context.step_number, step_count)
                self.assertTrue(trend.should_continue(loop.context))
        loop, trend = self.run_losses([(1.0, 1.0), (2.0, 0.0)], lookback_steps=1)
        self.assertEqual(loop.context.step_number, 2)
        self.assertTrue(trend.should_continue(loop.context))

    def test_invalid_lookback_is_rejected(self):
        for lookback in (0, -1):
            with self.subTest(lookback=lookback):
                with self.assertRaises(ValueError):
                    ZnUpscalerConfig(loss_lookback_steps=lookback)
                with self.assertRaises(ValueError):
                    ZnUpscalerLossTrendStage(lookback)

    def test_no_stopping_before_minimum(self):
        loop, trend = self.run_losses([(1.0, 1.0)] * 16, minimum_steps=12)
        self.assertEqual(loop.context.step_number, 12)
        self.assertFalse(trend.should_continue(loop.context))

    def test_minimum_between_boundaries_waits_for_complete_window(self):
        loop, trend = self.run_losses([(1.0, 1.0)] * 16, minimum_steps=10)
        self.assertEqual(loop.context.step_number, 12)
        self.assertFalse(trend.should_continue(loop.context))

    def test_improvement_at_minimum_overrides_earlier_worsening(self):
        losses = [(1.0, 1.0)] * 4 + [(0.0, 2.0)] * 4 + [(2.0, 0.0)] * 4
        loop, trend = self.run_losses(losses + [(1.0, 1.0)] * 4, minimum_steps=12)
        self.assertEqual(loop.context.step_number, 16)
        self.assertFalse(trend.should_continue(loop.context))

    def test_minimum_does_not_replace_two_window_warmup(self):
        loop, trend = self.run_losses([(1.0, 1.0)] * 12, minimum_steps=3)
        self.assertEqual(loop.context.step_number, 8)
        self.assertFalse(trend.should_continue(loop.context))

    def test_invalid_minimum(self):
        with self.assertRaises(ValueError):
            ZnUpscalerLossTrendStage(minimum_steps=-1)
        with self.assertRaises(ValueError):
            ZnUpscalerConfig(minimum_steps=-1)
        with self.assertRaises(ValueError):
            ZnUpscalerConfig(num_steps=40_000)
        ZnUpscalerConfig(profile=True, profile_only=True, num_steps=100)

    def test_profile_capture_completes_then_applies_stop_decision(self):
        with TemporaryDirectory() as directory:
            config = ZnUpscalerConfig(
                device="cpu", profile=True, profile_wait_steps=1,
                profile_warmup_steps=1, profile_active_steps=2, num_steps=8,
                loss_lookback_steps=1,
                minimum_steps=0,
            )
            object.__setattr__(config, "run_dir", Path(directory))
            trend = ZnUpscalerLossTrendStage(1, minimum_steps=0)
            loop = TrainingLoop(
                [LossStage([(1.0, 1.0)] * 8), trend], ZnUpscalerStepData, 8,
            )
            with patch("builtins.print"), patch(
                "terrain_higan.projects.zn_map_upscaler.profiling._save_capture",
            ) as save_capture:
                run_training_loop(loop, config, should_continue=trend.should_continue)
            self.assertEqual(loop.context.step_number, 4)
            save_capture.assert_called_once()


if __name__ == "__main__":
    unittest.main()
