import copy
from collections.abc import Callable, Sequence

import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm as apply_spectral_norm

ActivationFactory = Callable[[], nn.Module] | nn.Module


def _new_activation(activation: ActivationFactory) -> nn.Module:
    if isinstance(activation, nn.Module):
        return copy.deepcopy(activation)
    return activation()


def deep_linear(
    feature_sizes: Sequence[int],
    activation: ActivationFactory = nn.LeakyReLU,
    bias: bool = True,
) -> nn.Sequential:
    if len(feature_sizes) < 2:
        raise ValueError("deep_linear requires at least an input and output size")

    layers: list[nn.Module] = []
    for in_features, out_features in zip(feature_sizes, feature_sizes[1:]):
        layers.append(nn.Linear(in_features, out_features, bias=bias))
        layers.append(_new_activation(activation))

    return nn.Sequential(*layers)


def parse_conv2d_layer_spec(layer_spec: str) -> tuple[int, int, int, int]:
    """Return channels, kernel, stride, dilation from positional or prefixed specs.

    Positional syntax is channels/kernel[/stride[/dilation]]. Prefixed fields
    c/k/s/d may appear in any order; c and k are required, s and d default to 1.
    """
    parts = layer_spec.split("/")
    if parts[0][:1].isalpha():
        values = {"s": 1, "d": 1}
        specified = set()
        for part in parts:
            key = part[:1]
            if key not in ("c", "k", "s", "d") or key in specified:
                raise ValueError(f"Invalid or duplicate Conv2d field in {layer_spec!r}")
            values[key] = int(part[1:])
            specified.add(key)
        if not {"c", "k"} <= specified:
            raise ValueError("Prefixed Conv2d specs require c (channels) and k (kernel)")
        channels, kernel, stride, dilation = (values[key] for key in "cksd")
    else:
        if len(parts) not in (2, 3, 4):
            raise ValueError(f"Invalid Conv2d layer spec {layer_spec!r}; expected 'channels/kernel[/stride[/dilation]]'")
        channels, kernel = (int(value) for value in parts[:2])
        stride = int(parts[2]) if len(parts) >= 3 else 1
        dilation = int(parts[3]) if len(parts) == 4 else 1
    if min(channels, kernel, stride, dilation) <= 0:
        raise ValueError("Conv2d channels, kernel size, stride, and dilation must be positive")
    return channels, kernel, stride, dilation


def deep_conv2d(
    input_channels: int,
    layer_specs: str,
    activation: ActivationFactory = nn.LeakyReLU,
    *,
    spectral_norm: bool = False,
    **conv2d_kwargs: object,
) -> nn.Sequential:
    """Build c/k/s/d or positional convolutions, plus shuffle/factor operations.

    Explicit per-layer s/d override common kwargs. Omitted s/d inherit those
    kwargs, or PyTorch's default of 1 when no common value is supplied.
    """
    tokens = layer_specs.split()
    if not tokens:
        raise ValueError("deep_conv2d requires at least one layer spec")

    layers: list[nn.Module] = []
    in_channels = input_channels
    for token in tokens:
        parts = token.split("/")
        if parts[0] == "shuffle":
            if len(parts) != 2:
                raise ValueError(f"Invalid shuffle spec {token!r}; expected 'shuffle/factor'")
            factor = int(parts[1])
            if in_channels % (factor * factor):
                raise ValueError(f"shuffle/{factor} requires channels divisible by {factor * factor}")
            layers.append(nn.PixelShuffle(factor))
            in_channels //= factor * factor
            continue
        out_channels, kernel_size, stride, dilation = parse_conv2d_layer_spec(token)
        specified = {part[0] for part in parts} if parts[0][:1].isalpha() else set("cksd"[:len(parts)])
        layer_kwargs = dict(conv2d_kwargs)
        if "s" in specified:
            layer_kwargs["stride"] = stride
        if "d" in specified:
            layer_kwargs["dilation"] = dilation
        convolution = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            **layer_kwargs,
        )
        if spectral_norm:
            convolution = apply_spectral_norm(convolution)
        layers.append(convolution)
        layers.append(_new_activation(activation))
        in_channels = out_channels

    return nn.Sequential(*layers)
