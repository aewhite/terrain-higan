"""Forward layers for portable checkpoints."""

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


def upscaler_sin_cos_frequencies(log_pixel_step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return low and high frequencies, with a quarter-cycle per typical step at the high frequency."""
    high = 0.25 * (-log_pixel_step).exp()
    return high / 8.0, high


def upscaler_features(
    upscaled_input: torch.Tensor, noise: torch.Tensor, log_pixel_step: torch.Tensor,
) -> torch.Tensor:
    # The outermost bilinear sample depends on pixels outside a cropped parent tile.
    elevation = upscaled_input[..., 1:-1, 1:-1]
    features = [elevation]
    for frequency in upscaler_sin_cos_frequencies(log_pixel_step):
        phase = frequency * 2.0 * torch.pi * elevation
        features.extend((phase.sin(), phase.cos()))
    fine_noise = F.pixel_shuffle(noise.clamp(-5.0, 5.0), 2)
    features.append(fine_noise[..., 1:-1, 1:-1])
    return torch.cat(features, dim=1)


def center_2x2_blocks(values: torch.Tensor) -> torch.Tensor:
    # Pad by one block to support dynamic exports with just one parent row or column.
    blocks = F.pixel_unshuffle(F.pad(values, (0, 2, 0, 2)), 2)
    return F.pixel_shuffle(blocks - blocks.mean(dim=1, keepdim=True), 2)[..., :-2, :-2]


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

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sinh(values / self.vs) / self.vh
