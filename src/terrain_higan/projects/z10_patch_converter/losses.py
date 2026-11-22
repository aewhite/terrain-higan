"""Float64 non-DC batch-mean smooth-log-DCT matching."""
import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.etopo.dct_scaling import dct_basis
from terrain_higan.projects.z10_patch_converter.spectral import patch_dct_smooth_log_magnitudes


class DCTMeanLoss(nn.Module):
    def __init__(self, expected_log_mean, smoothing_epsilon):
        super().__init__()
        self.register_buffer("basis", torch.tensor(dct_basis(), dtype=torch.float64))
        target = torch.as_tensor(expected_log_mean, dtype=torch.float64)
        if target.shape != (99,) or not torch.isfinite(target).all():
            raise ValueError("DCT targets must contain 99 finite non-DC log means")
        self.register_buffer("target", target)
        epsilon = torch.as_tensor(smoothing_epsilon, dtype=torch.float64)
        if epsilon.shape != (99,) or not torch.isfinite(epsilon).all() or (epsilon <= 0).any():
            raise ValueError("DCT smoothing requires 99 finite positive epsilons")
        self.register_buffer("epsilon", epsilon)

    def log_means(self, patches):
        return patch_dct_smooth_log_magnitudes(patches, self.basis, self.epsilon).mean(dim=0)

    def forward(self, patches):
        actual = self.log_means(patches)
        return F.mse_loss(actual, self.target), actual
