"""DCT basis and coefficients for spectral diagnostics."""
from functools import lru_cache

import numpy as np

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
