"""Check stopping watches critic and generator adversarial trends only."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.stages import PatchGeneratorLossTrendStage, PatchGeneratorStepData
from terrain_higan.training.training_loop import TrainingLoop


class PatchGeneratorLossTrendTest(unittest.TestCase):
    def run_losses(self, windows, *, minimum=0, cap=None):
        trend = PatchGeneratorLossTrendStage(2, minimum_steps=minimum)
        losses = [values for window in windows for values in [window] * 2]

        class Feed:
            def run(self, context):
                for name, value in zip(("critic_loss", "generator_adversarial_loss", "hyperplane_loss", "drift_loss"),
                                       losses[context.step_number - 1]):
                    setattr(context.step_data, name, torch.tensor(value))

        loop = TrainingLoop([Feed(), trend], PatchGeneratorStepData, len(losses) if cap is None else cap)
        with patch("builtins.print"):
            loop.run(should_continue=trend.should_continue)
        return loop

    def test_each_requested_loss_can_keep_training(self):
        for second in ((2., 2., 2., 1.), (0., 0., 2., 1.)):
            with self.subTest(second=second):
                loop = self.run_losses([(1., 1., 1., 1.), second, second])
                self.assertEqual(loop.context.step_number, 6)

    def test_drift_improvement_does_not_keep_training(self):
        loop = self.run_losses([(1., 1., 1., 2.), (1., 1., 1., 1.), (2., 0., 0., 0.)])
        self.assertEqual(loop.context.step_number, 4)

    def test_hyperplane_improvement_does_not_keep_training(self):
        loop = self.run_losses([(1., 1., 2., 1.), (1., 1., 1., 1.), (2., 0., 0., 1.)])
        self.assertEqual(loop.context.step_number, 4)

    def test_minimum_is_respected_before_plateau_stop(self):
        loop = self.run_losses([(1., 1., 1., 1.)] * 6, minimum=5)
        self.assertEqual(loop.context.step_number, 6)

    def test_stopping_config_and_cli(self):
        for kwargs in ({"minimum_steps": -1}, {"minimum_steps": 11, "num_steps": 10}, {"loss_lookback_steps": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PatchGeneratorConfig(**kwargs)
        from terrain_higan.projects.patch_generator_etopo import train
        with (patch.object(train, "train_patch_generator") as launch,
              patch.object(train.tensorboard_helpers, "start_tensorboard_detached")):
            train.main(["--num-steps", "100", "--minimum-steps", "50", "--loss-lookback-steps", "10"])
        for call in launch.call_args_list:
            config = call.args[0]
            self.assertEqual((config.num_steps, config.minimum_steps, config.loss_lookback_steps), (100, 50, 10))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA host required")
    def test_early_stop_saves_completed_steps_instead_of_the_cap(self):
        from terrain_higan.projects.patch_generator_etopo import train

        class ConstantLosses:
            def run(self, context):
                for name in ("critic_loss", "generator_adversarial_loss", "hyperplane_loss"):
                    setattr(context.step_data, name, torch.tensor(1., device="cuda"))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = PatchGeneratorConfig(
                z_level=0, num_steps=10, minimum_steps=4, loss_lookback_steps=2,
                encoder_layer_specs="c8/k3 c4/k3 c2/k3", generator_layer_specs="c8/k3 c4/k3 c1/k1",
                critic_layer_specs="c8/k3 c4/k1", analysis_dir=root, model_dir=root / "models", run_root=root / "runs",
            )
            config.patch_mean_pdf_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(torch.tensor([[-1., 0., 1.], [1., 1., 1.]]), config.patch_mean_pdf_path)
            with patch.object(train, "PatchLoaderStage"), patch.object(train, "SelectPatchesStage"), \
                    patch.object(train, "TrainStage", return_value=ConstantLosses()), \
                    patch.object(train, "LogStage"), patch.object(train, "export_patch_generator", return_value={}), \
                    patch("torch.utils.tensorboard.SummaryWriter"), patch("builtins.print"):
                train.train_patch_generator(config)
            state = torch.load(config.model_run_dir / "training_state.pt", weights_only=True, map_location="cpu")
            self.assertEqual(state["steps"], 4)
