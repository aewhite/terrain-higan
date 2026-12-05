"""Select batch-scored weights independently of early-stopping windows."""
import math
from pathlib import Path
from shutil import copyfile
from collections.abc import Callable

import torch


class BestWeightsCheckpoint:
    def __init__(
        self, save_checkpoint: Callable[[int, float], None], *,
        path: Path, start_step: int, metric: str,
    ) -> None:
        self._save_checkpoint = save_checkpoint
        self.path, self.start_step, self.metric = path, start_step, metric
        self.selected_checkpoint: tuple[int, float] | None = None
        self.archived_checkpoint: tuple[int, float] | None = None

    def consider(self, step: int, loss: torch.Tensor) -> None:
        if step < self.start_step:
            return
        score = loss.detach().item()
        if not math.isfinite(score):
            return
        if self.selected_checkpoint is not None and score >= self.selected_checkpoint[1]:
            return
        # Called before optimizer.step(): these weights produced this score.
        self._save_checkpoint(step, score)
        self.selected_checkpoint = step, score
        if self.archived_checkpoint is None or score <= self.archived_checkpoint[1] * 0.95:
            archive = self.path.parent / "checkpoints" / f"generator_step_{step:06d}.safetensors"
            archive.parent.mkdir(parents=True, exist_ok=True)
            copyfile(self.path, archive)
            self.archived_checkpoint = step, score
            print(f"Step {step:,}: archived generator with {self.metric} {score:.6g}")
