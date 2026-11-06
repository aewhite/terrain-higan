"""Learned range with identity interior and unbounded logarithmic tails."""

import torch
from torch import nn


def soft_clip(x: torch.Tensor, minimum: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
    """Compress excess distance using 1% of the range as the log-tail scale.

    Above the maximum b, return b + s*log1p((x-b)/s); mirror below a.
    The function is continuous, strictly increasing, and has slope one at
    either boundary. Every finite value outside the range stays outside it.
    """
    scale = ((maximum - minimum) * 0.01).clamp_min(torch.finfo(x.dtype).eps)
    below = minimum - scale * torch.log1p((minimum - x).clamp_min(0) / scale)
    above = maximum + scale * torch.log1p((x - maximum).clamp_min(0) / scale)
    return torch.where(x < minimum, below, torch.where(x > maximum, above, x))


class SoftClipper(nn.Module):
    """Two scalar bounds trained exclusively by MSE to real-batch extrema."""

    def __init__(self, minimum: float, maximum: float) -> None:
        super().__init__()
        self.minimum = nn.Parameter(torch.tensor(float(minimum)))
        self.maximum = nn.Parameter(torch.tensor(float(maximum)))

    def ordered_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.minimum(self.minimum, self.maximum), torch.maximum(self.minimum, self.maximum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        minimum, maximum = self.ordered_bounds()
        # Adversarial and reconstruction losses train predictions, not limits.
        return soft_clip(x, minimum.detach(), maximum.detach())

    def range_loss(self, real: torch.Tensor) -> torch.Tensor:
        minimum, maximum = self.ordered_bounds()
        real = real.detach()
        return ((minimum - real.amin()).square() + (maximum - real.amax()).square()) / 2

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Existing generator checkpoints predate learned range parameters.
        if prefix + "minimum" not in state_dict and prefix + "maximum" not in state_dict:
            state_dict[prefix + "minimum"] = self.minimum.detach().clone()
            state_dict[prefix + "maximum"] = self.maximum.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
