"""Patch-standardized DCT measurements restored to global elevation units."""
import math

import torch


MAGNITUDE_FLOOR = 1e-15
RELATIVE_SMOOTHING = 0.01


def _standardized_coefficients(patches, basis):
    values = patches[:, 0].double()
    std = values.std(dim=(-2, -1), correction=0)[:, None]
    std = torch.where(std > 0, std, torch.ones_like(std))
    centered = values - values.mean(dim=(-2, -1), keepdim=True)
    basis = basis.double()
    coefficients = basis @ (centered / std[:, :, None]) @ basis.T
    return coefficients.flatten(1)[:, 1:], std


def patch_dct_log_magnitudes(patches, basis):
    """Return (batch, 99) log magnitudes, with DC excluded and no row filtering.

    DCT((x-mean)/std) = DCT(x)/std for non-DC coefficients. Restore log(std)
    after the transform, keeping the coefficient floor in original units.
    Constant patches use a unit divisor and receive the original-unit log floor.
    """
    coefficients, std = _standardized_coefficients(patches, basis)
    magnitudes = coefficients.abs()
    above_floor = magnitudes > MAGNITUDE_FLOOR / std
    # Avoid log(0) in inactive branches and give floored cells zero gradient.
    safe_magnitudes = torch.where(above_floor, magnitudes, torch.ones_like(magnitudes))
    restored = safe_magnitudes.log() + std.log()
    return torch.where(above_floor, restored, math.log(MAGNITUDE_FLOOR))


def patch_dct_smooth_log_magnitudes(patches, basis, epsilon):
    """Smooth log(abs(c)) as log(hypot(c, epsilon)), preserving every row.

    epsilon is a fixed positive original-unit value per non-DC frequency.
    hypot avoids squaring small coefficients and has a continuous derivative
    through coefficient zero. Restore each patch's scale before averaging.
    """
    coefficients, std = _standardized_coefficients(patches, basis)
    return torch.hypot(coefficients, epsilon / std).log() + std.log()
