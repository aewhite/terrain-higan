"""Per-patch population statistics."""

import torch


def patch_std_mean(patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.std_mean(patches, dim=(2, 3), correction=0, keepdim=True)
