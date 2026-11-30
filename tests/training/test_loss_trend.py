"""Exercise the shared full-window stopping rule independently of a trainer.

Loss direction, minimum duration, partial windows, and on-device detached
accumulation must behave identically for every consuming model project.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from terrain_higan.training.loss_trend import LossTrendStage
from terrain_higan.training.training_loop import TrainingContext, TrainingLoop


class LossTrendTest(unittest.TestCase):
    def run_losses(self, losses, *, lookback=2, minimum=0, cap=None):
        trend = LossTrendStage(lookback, minimum_steps=minimum, maximize=("critic",), minimize=("generator", "probe"))

        class Feed:
            def run(self, context):
                values = losses[context.step_number - 1]
                for name, value in zip(("critic", "generator", "probe"), values):
                    setattr(context.step_data, name, torch.tensor(value, requires_grad=True))

        loop = TrainingLoop([Feed(), trend], SimpleNamespace, len(losses) if cap is None else cap)
        with patch("builtins.print"):
            loop.run(should_continue=trend.should_continue)
        return loop, trend

    def test_any_improving_metric_continues(self):
        for current in ((2., 2., 2.), (0., 0., 2.), (0., 2., 0.)):
            with self.subTest(current=current):
                loop, trend = self.run_losses([(1., 1., 1.)] * 2 + [current] * 2 + [current])
                self.assertEqual(loop.context.step_number, 5)
                self.assertTrue(trend.should_continue(loop.context))

    def test_flat_or_worsening_all_metrics_stops(self):
        for current in ((1., 1., 1.), (0., 2., 2.)):
            with self.subTest(current=current):
                loop, trend = self.run_losses([(1., 1., 1.)] * 2 + [current] * 4)
                self.assertEqual(loop.context.step_number, 4)
                self.assertFalse(trend.should_continue(loop.context))

    def test_minimum_between_boundaries_and_two_window_warmup(self):
        loop, _ = self.run_losses([(1., 1., 1.)] * 12, minimum=5)
        self.assertEqual(loop.context.step_number, 6)
        loop, _ = self.run_losses([(1., 1., 1.)] * 12, minimum=1)
        self.assertEqual(loop.context.step_number, 4)

    def test_only_full_windows_can_decide_and_cap_always_applies(self):
        for cap in (1, 2, 3):
            loop, trend = self.run_losses([(1., 1., 1.)] * 12, cap=cap)
            self.assertEqual(loop.context.step_number, cap)
            self.assertTrue(trend.should_continue(loop.context))
        loop, _ = self.run_losses([(float(step), 1., 1.) for step in range(12)], cap=9)
        self.assertEqual(loop.context.step_number, 9)

    def test_means_override_last_sample_and_compare_adjacent_windows(self):
        losses = [(1., 1., 1.)] * 2 + [(3., 5., 5.), (0., 5., 5.)]
        loop, trend = self.run_losses(losses + [(1.25, 5., 5.)] * 4)
        self.assertEqual(loop.context.step_number, 6)
        self.assertEqual(trend._previous_means, (1.25, 5., 5.))
        self.assertTrue(all(not total.requires_grad and total.dtype == torch.float64 for total in trend._sums.values()))

    def test_invalid_configuration(self):
        for kwargs in ({"lookback_steps": 0}, {"lookback_steps": -1}, {"minimum_steps": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LossTrendStage(minimize=("loss",), **kwargs)
        with self.assertRaises(ValueError):
            LossTrendStage()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA host required")
    def test_cuda_accumulators_stay_on_device_without_graphs(self):
        trend = LossTrendStage(2, minimum_steps=0, minimize=("loss",))
        value = torch.tensor(1., device="cuda", requires_grad=True)
        with patch("builtins.print"):
            for step in (1, 2):
                trend.run(TrainingContext(step, SimpleNamespace(loss=value)))
        self.assertEqual(trend._sums["loss"].device.type, "cuda")
        self.assertFalse(trend._sums["loss"].requires_grad)
