"""Shared symmetric ELU adversarial objectives and critic score regularization."""

import torch
from torch.nn import functional as F


def raw_output_moments_loss(raw: torch.Tensor) -> torch.Tensor:
    """Encourage population mean zero and standard deviation one across the batch."""
    return raw.mean().square() + (raw.std(correction=0) - 1).square()


def generator_adversarial_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    return F.elu(-fake_scores).mean()


def critic_center_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    return torch.cat((real_scores, fake_scores), dim=0).mean(dim=0).square().mean()


def critic_loss_components(
    real_scores: torch.Tensor, fake_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        F.elu(fake_scores).mean() + F.elu(-real_scores).mean(),
        critic_center_loss(real_scores, fake_scores),
        torch.cat((real_scores, fake_scores), dim=0).abs().mean(),
    )
