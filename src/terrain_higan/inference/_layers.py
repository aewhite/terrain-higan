"""Forward layers for portable checkpoints."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .constants import UPSCALER_SHRINK


UPSCALED_INPUT_CHANNELS = 6


class FineGridUpscalerNetwork(nn.Sequential):
    """Run valid convolutions with the original fine-grid features at every layer."""

    def __init__(self, *layers: nn.Module) -> None:
        super().__init__(*layers)
        in_channels = UPSCALED_INPUT_CHANNELS
        margin = 0
        for index, layer in enumerate(layers):
            if index % 2:
                if not isinstance(layer, nn.LeakyReLU):
                    raise ValueError("Upscaler hidden convolutions require LeakyReLU")
                continue
            if not isinstance(layer, nn.Conv2d) or layer.in_channels != in_channels:
                raise ValueError("Expected an upscaler convolution with six fine-grid input features")
            kernel_height, kernel_width = layer.kernel_size
            dilation_height, dilation_width = layer.dilation
            if (layer.stride != (1, 1) or layer.padding != (0, 0)
                    or kernel_height != kernel_width or kernel_height % 2 == 0
                    or dilation_height != dilation_width):
                raise ValueError("Upscaler convolutions require square odd kernels, unit stride, and no padding")
            margin += dilation_height * (kernel_height // 2)
            in_channels = layer.out_channels + UPSCALED_INPUT_CHANNELS
        if not layers or len(layers) % 2 == 0 or layers[-1].out_channels != 1:
            raise ValueError("Upscaler output must have one residual channel")
        if 2 * (margin + 1) != UPSCALER_SHRINK:
            raise ValueError("Upscaler convolutions must shrink the fine grid by 14 pixels")

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        values = features
        margin = 0
        for index, layer in enumerate(self):
            if isinstance(layer, nn.Conv2d):
                if index:
                    original = features[..., margin:-margin, margin:-margin] if margin else features
                    values = torch.cat((values, original), dim=1)
                margin += layer.dilation[0] * (layer.kernel_size[0] // 2)
            values = layer(values)
        return values


def build_conv_network(layers: list[dict]) -> FineGridUpscalerNetwork:
    """Instantiate the checkpoint's ordered PyTorch layer descriptions."""
    layer_types = {"Conv2d": nn.Conv2d, "LeakyReLU": nn.LeakyReLU}
    return FineGridUpscalerNetwork(*(layer_types[layer["type"]](**layer["options"]) for layer in layers))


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


def upscaler_features(
    upscaled_input: torch.Tensor, noise: torch.Tensor, differences: torch.Tensor,
) -> torch.Tensor:
    # Keep the outermost bilinear samples only as neighbors of the feature centers.
    elevation = upscaled_input[..., 1:-1, 1:-1]
    fine_noise = F.pixel_shuffle(noise.clamp(-5.0, 5.0), 2)[..., 1:-1, 1:-1]
    return torch.cat((elevation, differences, fine_noise), dim=1)


class ElevationClipper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("min_x", torch.tensor(-torch.inf))
        self.register_buffer("max_x", torch.tensor(torch.inf))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values.clamp(self.min_x, self.max_x)


class ScaledSinh(nn.Module):
    """Inverse asinh response with the generator checkpoint's fitted scales."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("vs", torch.tensor(1.0))
        self.register_buffer("vh", torch.tensor(1.0))

    def forward(self, values: torch.Tensor, minimum: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
        limit = math.log(torch.finfo(values.dtype).max) - 1.0
        bounds = torch.asinh(torch.stack((minimum, maximum)) * self.vh).clamp(-limit, limit)
        argument = (values / self.vs).clamp(*bounds.unbind())
        return torch.sinh(argument) / self.vh
