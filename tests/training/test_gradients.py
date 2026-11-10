"""One critic graph must give each optimizer only its own objective's gradients."""
import copy

import torch
from torch import nn

from terrain_higan.training.gradients import assign_gradients
from terrain_higan.training.patch_losses import critic_loss_components, generator_adversarial_loss


def test_shared_critic_graph_matches_separate_objectives_and_preserves_input_gradients():
    torch.manual_seed(27)
    generator = nn.Linear(3, 4).double()
    critic = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 1)).double()
    reference_generator, reference_critic = copy.deepcopy(generator), copy.deepcopy(critic)
    noise, real = torch.randn(5, 3, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)

    def critic_inputs(patches):
        mean = patches.mean(1, keepdim=True)
        std = patches.std(1, correction=0, keepdim=True)
        return torch.cat(((patches - mean) / std, mean, std), dim=1)

    def critic_loss(real_scores, fake_scores):
        adversarial, center, l1 = critic_loss_components(real_scores, fake_scores)
        return adversarial + 0.03 * center + 0.01 * l1

    fake = generator(noise)
    real_scores, fake_scores = critic(torch.cat((critic_inputs(real), critic_inputs(fake)))).chunk(2)
    generator_loss = generator_adversarial_loss(fake_scores) + 0.2 * fake.square().mean()
    discriminator_loss = critic_loss(real_scores, fake_scores)
    generator_parameters, critic_parameters = tuple(generator.parameters()), tuple(critic.parameters())
    generator_gradients = torch.autograd.grad(generator_loss, generator_parameters, retain_graph=True)
    critic_gradients = torch.autograd.grad(discriminator_loss, critic_parameters)
    assert all(parameter.grad is None for parameter in (*generator_parameters, *critic_parameters))
    assign_gradients(generator_parameters, generator_gradients)
    assign_gradients(critic_parameters, critic_gradients)

    # Independent backwards isolate each objective by construction. The reference
    # generator must include gradients through scalar mean/std conditioning too.
    ref_fake = reference_generator(noise)
    ref_generator_loss = generator_adversarial_loss(reference_critic(critic_inputs(ref_fake))) + 0.2 * ref_fake.square().mean()
    ref_generator_loss.backward()
    reference_critic.zero_grad(set_to_none=True)
    ref_real_scores, ref_fake_scores = reference_critic(torch.cat((critic_inputs(real), critic_inputs(ref_fake.detach())))).chunk(2)
    critic_loss(ref_real_scores, ref_fake_scores).backward()
    for actual, expected in zip(generator_parameters, reference_generator.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)
    for actual, expected in zip(critic_parameters, reference_critic.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)
