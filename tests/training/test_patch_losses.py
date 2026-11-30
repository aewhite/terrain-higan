import math

import torch

from terrain_higan.training.patch_losses import critic_loss_components, generator_adversarial_loss


def test_critic_components_preserve_columns_and_regularize_scores():
    real = torch.tensor([[1., 4.], [3., 6.]])
    fake = torch.tensor([[-1., 2.], [-3., 0.]])
    adversarial, center, l1 = critic_loss_components(real, fake)
    expected = (2 * math.exp(-1) + math.exp(-4) + 2 * math.exp(-3) + math.exp(-6) - 4) / 4
    torch.testing.assert_close(adversarial, torch.tensor(expected))
    torch.testing.assert_close(center, torch.tensor(4.5))
    torch.testing.assert_close(l1, torch.tensor(2.5))


def test_elu_critic_loss_saturates_correct_signs_and_pushes_wrong_signs():
    real = torch.tensor([-2., 0., 2.], requires_grad=True)
    fake = torch.tensor([-2., 0., 2.], requires_grad=True)
    adversarial, _, _ = critic_loss_components(real, fake)
    adversarial.backward()
    torch.testing.assert_close(real.grad, torch.tensor([-1., -1., -math.exp(-2)]) / 3)
    torch.testing.assert_close(fake.grad, torch.tensor([math.exp(-2), 1., 1.]) / 3)


def test_elu_generator_loss_matches_the_critic_real_term_and_preserves_gradients():
    scores = torch.tensor([[-2., 0., 2.]], requires_grad=True)
    loss = generator_adversarial_loss(scores)
    torch.testing.assert_close(loss, torch.tensor((1 + math.exp(-2)) / 3))
    real_term, _, _ = critic_loss_components(scores, torch.zeros_like(scores))
    torch.testing.assert_close(loss, real_term)
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-1., -1., -math.exp(-2)]]) / 3)
