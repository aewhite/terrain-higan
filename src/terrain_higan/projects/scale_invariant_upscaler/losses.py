"""Paired discrimination: identify the real member of each shuffled terrain pair."""
import torch
from torch.nn import functional as F


def shuffle_critic_pairs(real_residuals, generated_residuals):
    """Shuffle only the two slots within each row, preserving source/target pairs."""
    real_first = torch.randint(2, (len(real_residuals), 1, 1, 1), device=real_residuals.device).bool()
    first = torch.where(real_first, real_residuals, generated_residuals)
    second = torch.where(real_first, generated_residuals, real_residuals)
    labels = real_first.flatten(1).to(real_residuals.dtype)
    return torch.cat((first, second), dim=1), labels


def paired_adversarial_losses(scores: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use opposite ELU objectives, accounting for the real slot in each row.

    A positive margin prefers the real member. Each model sees the linear
    penalty when losing and the saturating exponential branch when winning.
    """
    margin = (2 * labels.expand_as(scores) - 1) * scores
    return F.elu(-margin).mean(), F.elu(margin).mean()
