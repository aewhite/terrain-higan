"""Share window-based stopping between patch-generator and upscaler training.

Each project names the losses it wants to increase or decrease. By default compare adjacent,
complete, non-overlapping windows after a minimum training duration; any improving
loss keeps training. Accumulate on-device without retaining autograd graphs and
transfer means to the CPU only at window boundaries.
"""
import torch

from terrain_higan.training.training_loop import TrainingContext


class LossTrendStage:
    def __init__(
        self, lookback_steps: int = 10_000, *, minimum_steps: int = 50_000,
        maximize: tuple[str, ...] = (), minimize: tuple[str, ...] = (),
    ) -> None:
        if lookback_steps <= 0:
            raise ValueError("lookback_steps must be positive")
        if minimum_steps < 0:
            raise ValueError("minimum_steps must be non-negative")
        if not maximize and not minimize:
            raise ValueError("At least one loss must be monitored")
        self._lookback_steps = lookback_steps
        self._minimum_steps = minimum_steps
        self._loss_names = (*maximize, *minimize)
        self._directions = (1,) * len(maximize) + (-1,) * len(minimize)
        self._window_steps = 0
        self._sums: dict[str, torch.Tensor] | None = None
        self._previous_means: tuple[float, ...] | None = None
        self._should_continue = True

    @torch.no_grad()
    def run(self, context: TrainingContext) -> None:
        data = context.step_data
        if self._sums is None:
            self._sums = {
                name: getattr(data, name).new_zeros((), dtype=torch.float64)
                for name in self._loss_names
            }
        for name, total in self._sums.items():
            total.add_(getattr(data, name).detach())
        self._window_steps += 1
        if self._window_steps < self._lookback_steps:
            return

        means = tuple((torch.stack(tuple(self._sums.values())) / self._window_steps).tolist())
        comparison = self._comparison_window(means)
        if comparison is not None and context.step_number >= self._minimum_steps:
            self._should_continue = any(
                self._is_improving(name, direction, current, previous)
                for name, direction, current, previous in zip(
                    self._loss_names, self._directions, means, comparison,
                )
            )
        self._previous_means = means
        for total in self._sums.values():
            total.zero_()
        self._window_steps = 0
        description = ", ".join(
            f"{name.removesuffix('_loss')}={mean:.6g}"
            for name, mean in zip(self._loss_names, means)
        )
        print(f"Step {context.step_number:,}: {self._lookback_steps:,}-step loss means: {description}")
        if not self._should_continue:
            print("Stopping training: none of the monitored windowed losses is improving")

    def should_continue(self, context: TrainingContext) -> bool:
        return self._should_continue

    def _comparison_window(self, means: tuple[float, ...]) -> tuple[float, ...] | None:
        """Return the reference means for the just-completed window."""
        return self._previous_means

    def _is_improving(self, name: str, direction: int, current: float, previous: float) -> bool:
        """Projects may require more than a strict change for particular losses."""
        return direction * (current - previous) > 0
