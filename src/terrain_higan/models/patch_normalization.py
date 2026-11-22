"""Local asinh normalization shared by patch generators and critics."""

import torch


def patch_std_mean(patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.std_mean(patches, dim=(2, 3), correction=0, keepdim=True)


def normalize_with_stats(patches, std, mean):
    std = std.clamp_min(torch.finfo(patches.dtype).eps)
    return torch.asinh(2.0 * (patches - mean.reshape(-1, 1, 1, 1)) / std), std.log().flatten(1)


def normalize_patch(patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the local asinh patch, mean, and log population standard deviation."""
    std, mean = patch_std_mean(patches)
    normalized, log_std = normalize_with_stats(patches, std, mean)
    return normalized, mean.flatten(1), log_std
