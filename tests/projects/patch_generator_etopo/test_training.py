from terrain_higan.dataset_stats import TERRAIN_STATS
"""Check paired elevation conditioning and complete adversarial/probe updates.

Small synthetic batches exercise the training stages on CPU, with separately
marked CUDA cases to validate the same invariants on a selected GPU host.
"""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic, PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import (
    LogStage, PatchGeneratorStepData, SelectPatchesStage, TrainStage,
    critic_center_loss,
)
from terrain_higan.training.training_loop import TrainingContext
from terrain_higan.projects.patch_generator_etopo.scalar_parameters import create_generator_optimizer


@pytest.mark.parametrize(("args", "expected_levels", "first_predecessor"), [
    ([], list(range(11, 21)), None),
    (["--z-level", "10"], [10], None),
    (["--predecessor-path", "seed.pt"], list(range(11, 21)), Path("seed.pt")),
])
def test_main_trains_default_chain_or_selected_level(args, expected_levels, first_predecessor):
    from terrain_higan.projects.patch_generator_etopo import train
    with (patch.object(train, "train_patch_generator") as launch,
          patch.object(train.tensorboard_helpers, "start_tensorboard_detached") as start_tensorboard):
        train.main(args)
    configs = [call.args[0] for call in launch.call_args_list]
    assert [config.z_level for config in configs] == expected_levels
    assert configs[0].predecessor_path == first_predecessor
    assert all(config.predecessor_path is None for config in configs[1:])
    start_tensorboard.assert_called_once_with()
    assert PatchGeneratorConfig().z_level == 0


@pytest.mark.parametrize("z_level", (0, 1, 10))
def test_selection_pairs_real_means_with_generated_conditioning(z_level):
    config = PatchGeneratorConfig(z_level=z_level, candidates_per_batch=6, patches_per_batch=3)
    candidates = torch.randn(6, 1, config.patch_size, config.patch_size)
    data = PatchGeneratorStepData()
    data.candidate_patches = candidates
    indices = torch.tensor([5, 0, 3])
    with (
        patch("terrain_higan.projects.patch_generator_etopo.stages.select_pdf_weighted_patches", return_value=indices),
        patch("torch.randint", return_value=torch.full((3, 1, 1, 1), 4)),
    ):
        SelectPatchesStage(config, torch.ones(2, 3)).run(TrainingContext(1, data))
    expected = candidates[indices]
    torch.testing.assert_close(data.real_patches, expected.flip(-1))
    torch.testing.assert_close(data.target_elevation, expected.mean((2, 3)))


def run_training_step(device, z_level):
    torch.manual_seed(19)
    size = 3 if z_level == 0 else (4 if z_level == 1 else 10)
    real = torch.randn(8, 1, size, size) * 0.1
    probes = RandomHyperplanes(count=4, patch_size=size).to(device)
    generator = make_generator(z_level=z_level, patch_size=size).to(device)
    critic_specs = {
        3: "c8/k3 c4/k1",
        4: "c8/k3 c4/k2 c4/k1",
        10: "c8/k3 c4/k2/d2 c4/k3 c4/k2 c1/k1",
    }
    critic = PatchCritic(critic_specs[size]).to(device)
    generator_before = [parameter.detach().clone() for parameter in generator.parameters()]
    critic_before = [parameter.detach().clone() for parameter in critic.parameters()]
    stage = TrainStage(generator, critic, probes,
                       create_generator_optimizer(generator, learning_rate=1e-3, scalar_learning_rate=1e-2),
                       torch.optim.Adam(critic.parameters(), lr=1e-3), 1.0,
                       critic_center_loss_weight=0.02, critic_l1_loss_weight=0.00002)
    data = PatchGeneratorStepData()
    data.real_patches = real.to(device)
    data.target_elevation = data.real_patches.mean((2, 3))
    forwards = []
    critic_inputs, probe_inputs = [], []
    def capture_critic(module, arguments, result):
        forwards.append((module.training, result.detach().clone()))
        critic_inputs.append(tuple(argument.detach().clone() for argument in arguments))
    handle = critic.register_forward_hook(capture_critic)
    probe_handle = probes.register_forward_hook(lambda module, args, result: probe_inputs.append(args[0].detach().clone()))
    generator_inputs = []
    noise_handle = generator.generator_first_layer.register_forward_pre_hook(lambda module, args: generator_inputs.append(args[0].shape))
    with patch.object(probes, "refresh", wraps=probes.refresh) as refresh:
        stage.run(TrainingContext(1, data))
    refresh.assert_called_once()
    refresh.assert_called_once_with()
    noise_handle.remove()
    assert generator_inputs == [(8, 3, size + 4, size + 4)]
    handle.remove()
    probe_handle.remove()
    patches = torch.cat((data.real_patches, data.generated_patches))
    torch.testing.assert_close(critic_inputs[0], (
        torch.cat((probe_inputs[1], probe_inputs[0])),
        patches.mean((2, 3)),
        patches.std((2, 3), correction=0).log(),
    ))
    torch.testing.assert_close(probe_inputs[0], data.generated_normalized)
    torch.testing.assert_close(probe_inputs[1], data.real_normalized)
    assert any(not torch.equal(before, after) for before, after in zip(generator_before, generator.parameters()))
    assert any(not torch.equal(before, after) for before, after in zip(critic_before, critic.parameters()))
    assert torch.isfinite(data.generator_loss) and torch.isfinite(data.critic_loss)
    assert len(forwards) == 1 and forwards[0][0]
    real_scores, fake_scores = forwards[0][1].chunk(2)
    expected_adversarial = F.elu(fake_scores).mean() + F.elu(-real_scores).mean()
    expected_center = forwards[0][1].mean(dim=0).square().mean()
    expected_l1 = forwards[0][1].abs().mean()
    torch.testing.assert_close(data.critic_adversarial_loss, expected_adversarial)
    torch.testing.assert_close(data.critic_center_loss, expected_center)
    torch.testing.assert_close(data.critic_l1_loss, expected_l1)
    torch.testing.assert_close(data.critic_loss, expected_adversarial + 0.02 * expected_center + 0.00002 * expected_l1)
    torch.testing.assert_close(data.generator_adversarial_loss, F.elu(-fake_scores).mean())
    assert torch.isfinite(data.drift_loss) and data.drift_loss >= 0
    assert data.generated_drift.shape == (8, 1, 1, 1)
    torch.testing.assert_close(data.generator_loss,
                               data.generator_adversarial_loss + data.hyperplane_loss + data.drift_loss)
    assert data.real_probe_scores.shape == data.generated_probe_scores.shape == (8, 4)
    score_count = 9 if size == 10 else 4
    assert data.real_scores.shape == data.fake_scores.shape == (8, score_count)
    torch.testing.assert_close(data.generated_patches.mean((2, 3)), data.target_elevation, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(data.generated_normalized).all()
    assert critic.training and all(parameter.requires_grad for parameter in critic.parameters())
    assert all(parameter.grad is None for parameter in critic.parameters())
    writer = Mock()
    log_config = PatchGeneratorConfig(z_level=z_level, log_every_steps=1)
    LogStage(log_config, generator, writer, (-1., 1.)).run(TrainingContext(1, data))
    scalars = {call.args[0]: call.args[1] for call in writer.add_scalar.call_args_list}
    assert scalars["loss/critic_l1"] == data.critic_l1_loss.item()


def test_critic_l1_penalty_shrinks_large_opposite_scores():
    real = torch.randn(4, 1, 3, 3) * 0.1
    probes = RandomHyperplanes(count=2, patch_size=3)
    generator = make_generator(z_level=0, patch_size=3)
    critic = PatchCritic("c8/k3 c4/k1")
    with torch.no_grad():
        critic.network[-1].weight.zero_()
        critic.network[-1].bias.copy_(torch.tensor([100., -100., 100., -100.]))
    bias_before = critic.network[-1].bias.detach().clone()
    stage = TrainStage(generator, critic, probes, torch.optim.SGD(generator.parameters(), lr=0),
                       torch.optim.SGD(critic.parameters(), lr=1), 1.0,
                       critic_center_loss_weight=0, critic_l1_loss_weight=0.01)
    data = PatchGeneratorStepData()
    data.real_patches = real
    data.target_elevation = real.mean((2, 3))
    stage.run(TrainingContext(1, data))
    torch.testing.assert_close(data.critic_adversarial_loss, torch.tensor(99.))
    torch.testing.assert_close(data.critic_l1_loss, torch.tensor(100.))
    torch.testing.assert_close(data.critic_loss, torch.tensor(100.))
    torch.testing.assert_close(critic.network[-1].bias, bias_before - 0.2525 * bias_before.sign())
    assert (critic.network[-1].bias.abs() < bias_before.abs()).all()
    with pytest.raises(ValueError, match="critic_l1_loss_weight"):
        PatchGeneratorConfig(critic_l1_loss_weight=-1)


def test_critic_center_loss_keeps_separation_but_penalizes_common_offsets():
    real = torch.tensor([[4., 2.], [4., 2.]])
    fake = -real
    assert critic_center_loss(real, fake).item() == 0
    gap = fake.mean() - real.mean()
    for value in (-3., 3.):
        offset = torch.tensor(value, requires_grad=True)
        loss = critic_center_loss(real + offset, fake + offset)
        torch.testing.assert_close(loss, torch.tensor(9.))
        torch.testing.assert_close((fake + offset).mean() - (real + offset).mean(), gap)
        loss.backward()
        assert value * offset.grad.item() > 0
    # Independent score columns must not hide opposite offsets from one another.
    opposite = torch.tensor([[2., -2.]])
    torch.testing.assert_close(critic_center_loss(opposite, opposite), torch.tensor(4.))


@pytest.mark.parametrize("z_level", (0, 1, 10))
def test_training_step_cpu(z_level):
    run_training_step("cpu", z_level)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host required")
@pytest.mark.parametrize("z_level", (0, 1, 10))
def test_training_step_cuda(z_level):
    run_training_step("cuda", z_level)


def make_generator(**kwargs):
    config = PatchGeneratorConfig(z_level=kwargs["z_level"])
    return PatchGenerator(**{
        "encoder_layer_specs": config.encoder_layer_specs,
        "generator_layer_specs": config.generator_layer_specs,
        **kwargs,
    })


def test_raw_moments_loss_and_gradient():
    from terrain_higan.training.patch_losses import raw_output_moments_loss
    raw = torch.tensor([-1., 1.], requires_grad=True)
    assert raw_output_moments_loss(raw) == 0
    shifted = torch.tensor([0., 4.], requires_grad=True)
    loss = raw_output_moments_loss(shifted)
    torch.testing.assert_close(loss, torch.tensor(5.))
    loss.backward()
    assert torch.isfinite(shifted.grad).all()
