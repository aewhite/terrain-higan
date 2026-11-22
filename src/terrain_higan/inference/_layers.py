"""Forward layers for portable checkpoints."""

import torch
from torch import nn


def build_conv_network(layers: list[dict]) -> nn.Sequential:
    """Instantiate the checkpoint's ordered PyTorch layer descriptions."""
    layer_types = {"Conv2d": nn.Conv2d, "PixelShuffle": nn.PixelShuffle, "LeakyReLU": nn.LeakyReLU}
    return nn.Sequential(*(layer_types[layer["type"]](**layer["options"]) for layer in layers))


class ElevationClipper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("min_x", torch.tensor(-torch.inf))
        self.register_buffer("max_x", torch.tensor(torch.inf))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values.clamp(self.min_x, self.max_x)


class ScaledSinh(nn.Module):
    """Sinh response with the generator checkpoint's input log scale."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("hs", torch.tensor(0.0))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sinh(self.hs.exp() * values)
