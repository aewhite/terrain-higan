"""Match high-frequency detail to the high-zoom DCT projections."""

import csv
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.etopo.dct_scaling import MAGNITUDE_FLOOR, dct_basis


def centered_dct_coefficients(patches: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Return flattened non-DC coefficients for each z0-normalized elevation patch."""
    patches = patches.double().squeeze(1)
    centered = patches - patches.mean(dim=(-2, -1), keepdim=True)
    return (basis @ centered @ basis.T).flatten(1)[:, 1:]


class ReferenceSpectrumLoss(nn.Module):
    def __init__(self, predictions_path: Path, z_level: int, patch_size: int) -> None:
        super().__init__()
        expected_cells = {(row, col) for row in range(patch_size) for col in range(patch_size)} - {(0, 0)}
        targets = {}
        with predictions_path.open(newline="") as file:
            for entry in csv.DictReader(file):
                if int(entry["zoom"]) != z_level:
                    continue
                cell = (int(entry["row"]), int(entry["col"]))
                if cell == (0, 0):
                    continue
                value = float(entry["predicted_log_mean"])
                if cell not in expected_cells or cell in targets or not math.isfinite(value):
                    raise ValueError(f"Invalid DCT prediction for z{z_level} at {cell} in {predictions_path}")
                targets[cell] = value
        if targets.keys() != expected_cells:
            raise ValueError(f"{predictions_path} needs all {len(expected_cells)} non-DC predictions for z{z_level}")
        cells = sorted(expected_cells)
        cutoff = patch_size // 2
        low = [index for index, cell in enumerate(cells) if max(cell) < cutoff]
        high = [index for index, cell in enumerate(cells) if max(cell) >= cutoff]
        self.register_buffer("basis", torch.from_numpy(dct_basis(patch_size)))
        self.register_buffer("target", torch.tensor([targets[cell] for cell in cells], dtype=torch.float64))
        self.register_buffer("gradient_floor", (0.1 * self.target.exp()).clamp_min(MAGNITUDE_FLOOR))
        self.register_buffer("low_indices", torch.tensor(low, dtype=torch.long))
        self.register_buffer("high_indices", torch.tensor(high, dtype=torch.long))

    def mean_log_magnitudes(self, patches: torch.Tensor, *, stabilize_gradient: bool = False) -> torch.Tensor:
        coefficients = centered_dct_coefficients(patches, self.basis)
        logs = coefficients.abs().clamp_min(MAGNITUDE_FLOOR).log()
        if stabilize_gradient:
            # Keep the exact loss values and bound the derivative near zero.
            smooth = 0.5 * (coefficients.square() + self.gradient_floor.square()).log()
            logs = logs.detach() + (smooth - smooth.detach())
        return logs.mean(dim=0)

    def low_frequency_mse(self, log_magnitudes: torch.Tensor) -> torch.Tensor:
        indices = self.low_indices
        return F.mse_loss(log_magnitudes[indices], self.target[indices])

    def high_frequency_mse(self, log_magnitudes: torch.Tensor) -> torch.Tensor:
        indices = self.high_indices
        return F.mse_loss(log_magnitudes[indices], self.target[indices])

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.high_frequency_mse(self.mean_log_magnitudes(patches))
