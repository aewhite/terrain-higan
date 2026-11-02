import torch

from terrain_higan.training.patch_losses import critic_loss_components


def test_critic_components_preserve_columns_and_regularize_scores():
    real = torch.tensor([[1., 4.], [3., 6.]])
    fake = torch.tensor([[-1., 2.], [-3., 0.]])
    wasserstein, center, l1 = critic_loss_components(real, fake)
    torch.testing.assert_close(wasserstein, torch.tensor(-4.))
    torch.testing.assert_close(center, torch.tensor(4.5))
    torch.testing.assert_close(l1, torch.tensor(2.5))
