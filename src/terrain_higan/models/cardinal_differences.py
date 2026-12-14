import torch
from torch import nn
from torch.nn import functional as F


class CardinalDifferences(nn.Module):
    """Compute north, east, south, and west neighbor minus center with a valid convolution."""

    def __init__(self) -> None:
        super().__init__()
        kernel = torch.tensor((
            ((0, 1, 0), (0, -1, 0), (0, 0, 0)),
            ((0, 0, 0), (0, -1, 1), (0, 0, 0)),
            ((0, 0, 0), (0, -1, 0), (0, 1, 0)),
            ((0, 0, 0), (1, -1, 0), (0, 0, 0)),
        ), dtype=torch.float32).unsqueeze(1)
        self.register_buffer("kernel", kernel, persistent=False)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        return F.conv2d(grid, self.kernel)
