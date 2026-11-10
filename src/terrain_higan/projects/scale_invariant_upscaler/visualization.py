"""Simple fixed-range views for normalized terrain and residuals."""
import torch
from torch.nn import functional as F


def grayscale_grid(patches: torch.Tensor) -> torch.Tensor:
    # A shared display range preserves relative contrast between patches.
    images = ((patches.detach().clamp(-3, 3) + 3) / 6).repeat(1, 3, 1, 1)
    images = F.interpolate(images, scale_factor=4, mode="nearest")
    return torch.cat([F.pad(image, (0, 2, 0, 2)) for image in images], dim=2)
