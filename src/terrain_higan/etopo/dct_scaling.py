"""Mean-preserving spectral targets for z11–z20, derived directly from z10."""
from functools import lru_cache

import numpy as np
import torch

from terrain_higan.dataset_stats import load_dct_log_magnitude_shift
from terrain_higan.paths import DEFAULT_DATA_DIR

PATCH_SIZE = 10
MAGNITUDE_FLOOR = 1e-12
RAW_DCT_PREDICTIONS_PATH = DEFAULT_DATA_DIR / "analysis" / "raw_dct_predictions.csv"


@lru_cache(maxsize=4)
def dct_basis(patch_size: int = PATCH_SIZE) -> np.ndarray:
    positions = np.arange(patch_size) + 0.5
    frequencies = np.arange(patch_size)[:, None]
    basis = np.cos(np.pi / patch_size * frequencies * positions)
    basis *= np.sqrt(2 / patch_size)
    basis[0] /= np.sqrt(2)
    return basis


def dct_coefficients(patches: np.ndarray) -> np.ndarray:
    basis = dct_basis()
    return basis @ patches.astype(np.float64) @ basis.T


class DCTPatchTransform:
    """Prepare gains once; keep Torch matrices on each input device/dtype."""

    def __init__(self, shift, z_level: int):
        self.basis = dct_basis()
        self.gain = np.exp((z_level - 10) * np.asarray(shift, dtype=np.float64))
        self.gain[0, 0] = 0  # Transform centered deviations; restore the mean separately.
        self._torch_matrices = {}

    def __call__(self, patches):
        if patches.shape[-2:] != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError("DCT super scaling requires 10x10 patches")
        if isinstance(patches, torch.Tensor):
            key = patches.device, patches.dtype
            if key not in self._torch_matrices:
                self._torch_matrices[key] = (
                    torch.tensor(self.basis, device=patches.device, dtype=patches.dtype),
                    torch.tensor(self.gain, device=patches.device, dtype=patches.dtype),
                )
            basis, gain = self._torch_matrices[key]
            mean = patches.mean(dim=(-2, -1), keepdim=True)
            coefficients = basis @ (patches - mean) @ basis.T
            deviations = basis.T @ (coefficients * gain) @ basis
            return mean + (deviations - deviations.mean(dim=(-2, -1), keepdim=True))
        mean = patches.mean(axis=(-2, -1), keepdims=True)
        coefficients = self.basis @ (patches - mean) @ self.basis.T
        deviations = self.basis.T @ (coefficients * self.gain) @ self.basis
        return mean + (deviations - deviations.mean(axis=(-2, -1), keepdims=True))


@lru_cache(maxsize=10)
def synthetic_transform(z_level: int) -> DCTPatchTransform:
    return DCTPatchTransform(load_dct_log_magnitude_shift(), z_level)


def real_targets(patches: torch.Tensor, z_level: int) -> torch.Tensor:
    return synthetic_transform(z_level)(patches) if z_level > 10 else patches
