"""Asinh normalization with learned horizontal and vertical log scales."""

import torch
from torch import nn


def scaled_asinh(x, hs, vs):
    return torch.exp(vs) * torch.asinh(torch.exp(hs) * x)


class ScaledAsinh(nn.Module):
    """Learn independent log scales for the input and output."""

    def __init__(self, hs=0.0, vs=0.0):
        super().__init__()
        self.hs = nn.Parameter(torch.tensor(float(hs)))
        self.vs = nn.Parameter(torch.tensor(float(vs)))

    def forward(self, x):
        return scaled_asinh(x, self.hs, self.vs)
