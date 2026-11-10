"""Paired discrimination: identify the real member of each shuffled terrain pair."""
import torch
from torch.nn import functional as F


def shuffle_critic_pairs(real_normalized, generated_normalized, real_mean, generated_mean, real_std, generated_std):
    """Shuffle only the two slots within each row, preserving source/target pairs."""
    real_first = torch.randint(2, (len(real_normalized), 1, 1, 1), device=real_normalized.device).bool()
    first = torch.where(real_first, real_normalized, generated_normalized)
    second = torch.where(real_first, generated_normalized, real_normalized)
    means = torch.cat((torch.where(real_first, real_mean, generated_mean),
                       torch.where(real_first, generated_mean, real_mean)), dim=1).flatten(1)
    stds = torch.cat((torch.where(real_first, real_std, generated_std),
                      torch.where(real_first, generated_std, real_std)), dim=1).flatten(1)
    labels = real_first.flatten(1).to(real_normalized.dtype)
    return torch.cat((first, second), dim=1), means, stds, labels


def paired_adversarial_losses(scores: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use opposite ELU objectives, accounting for the real slot in each row.

    A positive margin prefers the real member. Each model sees the linear
    penalty when losing and the saturating exponential branch when winning.
    """
    margin = (2 * labels.expand_as(scores) - 1) * scores
    return F.elu(-margin).mean(), F.elu(margin).mean()
