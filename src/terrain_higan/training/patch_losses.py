"""Shared Wasserstein patch-critic objectives; each score column stays centered."""

import torch


def critic_center_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    return torch.cat((real_scores, fake_scores), dim=0).mean(dim=0).square().mean()


def critic_loss_components(
    real_scores: torch.Tensor, fake_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        fake_scores.mean() - real_scores.mean(),
        critic_center_loss(real_scores, fake_scores),
        torch.cat((real_scores, fake_scores), dim=0).abs().mean(),
    )
