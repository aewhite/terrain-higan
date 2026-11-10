import math

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.projects.scale_invariant_upscaler.losses import shuffle_critic_pairs, paired_adversarial_losses


def test_pair_shuffle_keeps_each_source_target_and_scalar_context_together(monkeypatch):
    order = torch.tensor([1, 0, 0, 1]).reshape(4, 1, 1, 1)
    monkeypatch.setattr("terrain_higan.projects.scale_invariant_upscaler.losses.torch.randint",
                        lambda high, size, device: order.to(device))
    ids = torch.arange(4.).reshape(4, 1, 1, 1)
    real = ids.expand(-1, 1, 10, 10)
    generated = (real + 100).clone().requires_grad_()
    real_mean, real_std = ids + 10, ids + 20
    fake_mean, fake_std = (ids + 110).requires_grad_(), (ids + 120).requires_grad_()
    pairs, means, stds, labels = shuffle_critic_pairs(real, generated, real_mean, fake_mean, real_std, fake_std)
    assert pairs.shape == (4, 2, 10, 10)
    assert means.shape == stds.shape == (4, 2)
    torch.testing.assert_close(labels, order.flatten(1).float())
    for row, first_real in enumerate(order.flatten().tolist()):
        first, second = (real[row], generated[row]) if first_real else (generated[row], real[row])
        torch.testing.assert_close(pairs[row, :1], first)
        torch.testing.assert_close(pairs[row, 1:], second)
        for actual, real_value, fake_value in ((means, real_mean, fake_mean), (stds, real_std, fake_std)):
            expected = torch.stack((real_value[row].squeeze(), fake_value[row].squeeze()))
            torch.testing.assert_close(actual[row], expected if first_real else expected.flip(0))
    # Neither slot nor its moment context detaches generated values.
    (pairs.sum() + means.sum() + stds.sum()).backward()
    for value in (generated, fake_mean, fake_std):
        torch.testing.assert_close(value.grad, torch.ones_like(value))


@pytest.mark.parametrize("magnitude", [-1000., -2., 0., 2., 1000.])
def test_paired_elu_opposes_generator_and_critic_and_is_invariant_to_slot_convention(magnitude):
    labels = torch.tensor([[1.], [0.]])
    scores = torch.tensor([[magnitude], [-magnitude]], requires_grad=True)
    critic_loss, generator_loss = paired_adversarial_losses(scores, labels)
    assert torch.isfinite(critic_loss) and torch.isfinite(generator_loss)
    torch.testing.assert_close(critic_loss, F.elu(torch.tensor(-magnitude)))
    torch.testing.assert_close(generator_loss, F.elu(torch.tensor(magnitude)))
    swapped_critic, swapped_generator = paired_adversarial_losses(-scores, 1 - labels)
    torch.testing.assert_close(swapped_critic, critic_loss)
    torch.testing.assert_close(swapped_generator, generator_loss)
    critic_gradient, = torch.autograd.grad(critic_loss, scores, retain_graph=True)
    generator_gradient, = torch.autograd.grad(generator_loss, scores)
    critic_slope = 1. if magnitude <= 0 else math.exp(-magnitude)
    generator_slope = 1. if magnitude >= 0 else math.exp(magnitude)
    torch.testing.assert_close(critic_gradient, torch.tensor([[-critic_slope], [critic_slope]]) / 2)
    torch.testing.assert_close(generator_gradient, torch.tensor([[generator_slope], [-generator_slope]]) / 2)
    if magnitude == 0:
        assert critic_loss.item() == generator_loss.item() == 0


def test_both_slot_orders_use_linear_penalty_when_wrong_and_exponential_tail_when_right():
    # The first two pairs prefer real; the last two prefer generated. Each
    # group includes both possible slot orders.
    scores = torch.tensor([[2.], [-2.], [-2.], [2.]], requires_grad=True)
    labels = torch.tensor([[1.], [0.], [1.], [0.]])
    critic_loss, generator_loss = paired_adversarial_losses(scores, labels)
    tail = math.exp(-2)
    expected_loss = torch.tensor((2 * (tail - 1) + 4) / 4)
    torch.testing.assert_close(critic_loss, expected_loss)
    torch.testing.assert_close(generator_loss, expected_loss)
    critic_gradient, = torch.autograd.grad(critic_loss, scores, retain_graph=True)
    generator_gradient, = torch.autograd.grad(generator_loss, scores)
    torch.testing.assert_close(critic_gradient, torch.tensor([[-tail], [tail], [-1.], [1.]]) / 4)
    torch.testing.assert_close(generator_gradient, torch.tensor([[1.], [-1.], [tail], [-tail]]) / 4)
