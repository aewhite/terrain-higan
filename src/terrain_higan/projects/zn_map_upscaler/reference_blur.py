"""Fit the strength of a mean-preserving curvature smoother."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.projects.zn_map_upscaler.spectral_loss import ReferenceSpectrumLoss

PARENT_HALO = 1
CHILD_HALO = 2 * PARENT_HALO


def _slopes(values: torch.Tensor) -> torch.Tensor:
    steps = values.diff(dim=-1)
    return torch.cat((steps[..., :1], (steps[..., :-1] + steps[..., 1:]) / 2, steps[..., -1:]), dim=-1)


def reference_window(patch: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
    """Surround a refined patch with a linear reconstruction of its parent halo."""
    parents = parents.double().clone()
    parents[..., PARENT_HALO:-PARENT_HALO, PARENT_HALO:-PARENT_HALO] = F.avg_pool2d(patch.double(), 2)
    dx = _slopes(parents) / 4
    dy = _slopes(parents.transpose(-1, -2)).transpose(-1, -2) / 4
    children = F.pixel_shuffle(torch.cat((parents - dx - dy, parents + dx - dy,
                                          parents - dx + dy, parents + dx + dy), dim=1), 2)
    children[..., CHILD_HALO:-CHILD_HALO, CHILD_HALO:-CHILD_HALO] = patch
    return children.to(patch.dtype)


class ReferenceBlur:
    """Solve fidelity plus curvature with every 2×2 average fixed."""

    def __init__(self, size: int, *, device: torch.device | str = "cpu") -> None:
        parent_size = size // 2
        count = parent_size**2
        self.identity = torch.eye(size**2, dtype=torch.float64, device=device)
        images = self.identity.reshape(-1, size, size)
        dxx = images.diff(n=2, dim=-1)
        dyy = images.diff(n=2, dim=-2)
        dxy = images.diff(dim=-1).diff(dim=-2)
        derivatives = torch.cat((dxx.flatten(1), dyy.flatten(1), math.sqrt(2) * dxy.flatten(1)), dim=1)
        curvature = derivatives @ derivatives.T

        # These orthonormal block patterns span exactly the zero-mean changes.
        patterns = self.identity.new_tensor([[-1, 1, -1, 1], [-1, -1, 1, 1], [1, -1, -1, 1]]) / 2
        blocks = torch.eye(count, dtype=patterns.dtype, device=device)[:, None, None, :] * patterns[None, :, :, None]
        basis = F.pixel_shuffle(blocks.reshape(3 * count, 4, parent_size, parent_size), 2).flatten(1).T
        self.eigenvalues, vectors = torch.linalg.eigh(basis.T @ curvature @ basis)
        self.modes = basis @ vectors
        self.projected_curvature = self.modes.T @ curvature

    def matrix(self, strength: float) -> torch.Tensor:
        # strength = lambda / (1 + lambda), including both zero and infinite lambda.
        correction = strength / (1 - strength + strength * self.eigenvalues)
        return self.identity - (self.modes * correction) @ self.projected_curvature


class FrozenReferenceBlur(nn.Module):
    def __init__(self, matrix: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("matrix", matrix)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return _center_patch(_apply_matrix(windows, self.matrix)).to(windows.dtype)


def _apply_matrix(windows: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return (windows.flatten(1).to(matrix) @ matrix.T).reshape_as(windows)


def _center_patch(windows: torch.Tensor) -> torch.Tensor:
    return windows[..., CHILD_HALO:-CHILD_HALO, CHILD_HALO:-CHILD_HALO]


def _curvature_energy(windows: torch.Tensor) -> torch.Tensor:
    patches = _center_patch(windows)
    axes = torch.cat((patches, patches.transpose(-2, -1)), dim=1)
    energy = axes.diff(n=2, dim=-1).square()
    border = energy[..., [0, -1]]
    window_axes = torch.cat((windows, windows.transpose(-2, -1)), dim=1)
    # Stencils spanning both sides of the seam, in the direction normal to it.
    seam = window_axes[..., CHILD_HALO:-CHILD_HALO, :].diff(n=2, dim=-1)[..., [0, 1, -2, -1]]
    return torch.stack((energy.mean(), border.mean(), border.flatten(1).amax(dim=1).mean(), seam.square().mean()))


@torch.no_grad()
def fit_reference_blur(
    windows: torch.Tensor, spectrum: ReferenceSpectrumLoss, *, steps: int, strength: float | None = None,
) -> tuple[FrozenReferenceBlur, dict[str, float | int]]:
    """Select a strength against the high-frequency DCT targets or use an explicit strength."""
    windows = windows.detach().double()
    initial = _center_patch(windows)
    size = initial.shape[-1]
    blur = ReferenceBlur(windows.shape[-1], device=windows.device)
    transpose = torch.arange(size**2, device=windows.device).reshape(size, size).T.flatten()[1:] - 1

    def augmented_spectrum(patches):
        # Flips preserve DCT magnitudes and quarter turns swap the axes.
        logs = spectrum.mean_log_magnitudes(patches)
        return (logs + logs[transpose]) * 0.5

    initial_logs = augmented_spectrum(initial)
    initial_curvature = _curvature_energy(windows)
    initial_high_mse = spectrum.high_frequency_mse(initial_logs).item()
    best_strength, best_step, best_mse = 0.0, 0, initial_high_mse
    best_matrix, best_logs, best_curvature = blur.identity, initial_logs, initial_curvature
    if strength is None:
        candidates = ((step / steps) ** 2 for step in range(1, steps + 1))
    else:
        candidates = (strength,) if strength > 0 else ()
    for step, candidate in enumerate(candidates, start=1):
        matrix = blur.matrix(candidate)
        smoothed = _apply_matrix(windows, matrix)
        logs = augmented_spectrum(_center_patch(smoothed))
        high_mse = spectrum.high_frequency_mse(logs).item()
        curvature = _curvature_energy(smoothed)
        if strength is not None or (high_mse < best_mse and (curvature <= initial_curvature).all()):
            best_strength, best_step, best_mse = candidate, step, high_mse
            best_matrix, best_logs, best_curvature = matrix, logs, curvature

    metrics = {
        "blur_strength": best_strength,
        "high_mse_before": initial_high_mse,
        "high_mse_after": best_mse,
        "low_mse_before": spectrum.low_frequency_mse(initial_logs).item(),
        "low_mse_after": spectrum.low_frequency_mse(best_logs).item(),
        "matrix_delta_rms": (best_matrix - blur.identity).square().mean().sqrt().item(),
        "selected_step": best_step,
    }
    curvature_names = ("curvature", "border_curvature", "border_peak_curvature", "seam_curvature")
    for name, before, after in zip(curvature_names, initial_curvature.sqrt(), best_curvature.sqrt()):
        metrics[f"{name}_rms_before"] = before.item()
        metrics[f"{name}_rms_after"] = after.item()
    return FrozenReferenceBlur(best_matrix), metrics
