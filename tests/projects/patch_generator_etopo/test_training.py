"""Check paired elevation conditioning and complete adversarial/probe updates.

Small synthetic batches exercise the training stages on CPU, with separately
marked CUDA cases to validate the same invariants on a selected GPU host.
"""

from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.etopo.analyze_patches import fit_patch_hyperplanes
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.hyperplanes import PatchHyperplanes
from terrain_higan.projects.patch_generator_etopo.models import PatchCritic, PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import (
    LogStage, PatchGeneratorStepData, SelectPatchesStage, TrainStage, real_targets,
    critic_center_loss,
)
from terrain_higan.training.training_loop import TrainingContext


def test_cli_resolves_generator_layout_after_selecting_the_level():
    from terrain_higan.projects.patch_generator_etopo import train

    with patch.object(train, "train_patch_generator") as launch:
        train.main(["--z-level", "20"])
        assert launch.call_args.args[0].encoder_layer_specs == PatchGeneratorConfig(z_level=20).encoder_layer_specs
        train.main(["--z-level", "0"])
        assert launch.call_args.args[0].encoder_layer_specs == PatchGeneratorConfig(z_level=0).encoder_layer_specs
        encoder, generator = "c8/k3 c4/k3 c2/k3", "c8/k3 c4/k3 c1/k1"
        train.main(["--z-level", "0", "--encoder-layer-specs", encoder, "--generator-layer-specs", generator])
        assert launch.call_args.args[0].encoder_layer_specs == encoder
        assert launch.call_args.args[0].generator_layer_specs == generator
        train.main(["--critic-center-loss-weight", "0.02"])
        assert launch.call_args.args[0].critic_center_loss_weight == 0.02
        train.main(["--critic-l1-loss-weight", "0.00002"])
        assert launch.call_args.args[0].critic_l1_loss_weight == 0.00002
        train.main(["--preview-elevation-count", "6"])
        assert launch.call_args.args[0].preview_elevation_count == 6


@pytest.mark.parametrize("z_level", (0, 1, 11))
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
    expected = real_targets(candidates, z_level)[indices]
    torch.testing.assert_close(data.real_patches, expected.flip(-1))
    torch.testing.assert_close(data.target_elevation, expected.mean((2, 3)))


def run_training_step(device, z_level):
    torch.manual_seed(19)
    size = 3 if z_level == 0 else (4 if z_level == 1 else 10)
    real = torch.randn(8, 1, size, size) * 0.1
    artifact = fit_patch_hyperplanes(real, z_level, count=4)
    probes = PatchHyperplanes(artifact, z_level=z_level, patch_size=size).to(device)
    generator = PatchGenerator(z_level=z_level, patch_size=size, patch_deviation_divisor=artifact["patch_deviation_divisor"]).to(device)
    critic_specs = {
        3: "8/3 4/1",
        4: "8/3 4/2 4/1",
        10: "8/3 c4/k2/d2 4/3 4/2 1/1",
    }
    critic = PatchCritic(critic_specs[size]).to(device)
    generator_before = [parameter.detach().clone() for parameter in generator.parameters()]
    critic_before = [parameter.detach().clone() for parameter in critic.parameters()]
    stage = TrainStage(generator, critic, probes, torch.optim.Adam(generator.parameters(), lr=1e-3),
                       torch.optim.Adam(critic.parameters(), lr=1e-3), 1.0,
                       critic_center_loss_weight=0.02, critic_l1_loss_weight=0.00002)
    data = PatchGeneratorStepData()
    data.real_patches = real_targets(real.to(device), z_level)
    data.target_elevation = data.real_patches.mean((2, 3))
    forwards = []
    def capture_critic(module, arguments, result):
        forwards.append((module.training, result.detach().clone()))
    handle = critic.register_forward_hook(capture_critic)
    generator_inputs = []
    noise_handle = generator.register_forward_pre_hook(lambda module, args: generator_inputs.append(args[0].shape))
    with patch.object(probes, "refresh", wraps=probes.refresh) as refresh:
        stage.run(TrainingContext(1, data))
    refresh.assert_called_once()
    torch.testing.assert_close(refresh.call_args.args[0], data.real_normalized)
    noise_handle.remove()
    assert generator_inputs == [(8, 1, size + 4, size + 4)]
    handle.remove()
    assert any(not torch.equal(before, after) for before, after in zip(generator_before, generator.parameters()))
    assert any(not torch.equal(before, after) for before, after in zip(critic_before, critic.parameters()))
    assert torch.isfinite(data.generator_loss) and torch.isfinite(data.critic_loss)
    assert len(forwards) == 2 and forwards[0][0] and not forwards[1][0]
    real_scores, fake_scores = forwards[0][1].chunk(2)
    expected_adversarial = F.elu(fake_scores).mean() + F.elu(-real_scores).mean()
    expected_center = forwards[0][1].mean(dim=0).square().mean()
    expected_l1 = forwards[0][1].abs().mean()
    torch.testing.assert_close(data.critic_adversarial_loss, expected_adversarial)
    torch.testing.assert_close(data.critic_center_loss, expected_center)
    torch.testing.assert_close(data.critic_l1_loss, expected_l1)
    torch.testing.assert_close(data.critic_loss, expected_adversarial + 0.02 * expected_center + 0.00002 * expected_l1)
    torch.testing.assert_close(data.generator_adversarial_loss, F.elu(-forwards[1][1]).mean())
    assert torch.isfinite(data.drift_loss) and data.drift_loss >= 0
    assert data.generated_drift.shape == (8, 1, 1, 1)
    torch.testing.assert_close(data.generator_loss,
                               data.clip_range_loss + data.generator_adversarial_loss + data.hyperplane_loss + data.drift_loss)
    assert data.real_probe_scores.shape == data.generated_probe_scores.shape == (8, 4)
    score_count = 9 if size == 10 else 4
    assert data.real_scores.shape == data.fake_scores.shape == (8, score_count)
    torch.testing.assert_close(data.generated_patches.mean((2, 3)), data.target_elevation, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(data.generated_normalized, probes.normalize(data.generated_patches))
    assert critic.training and all(parameter.requires_grad for parameter in critic.parameters())
    assert all(parameter.grad is None for parameter in critic.parameters())
    writer = Mock()
    log_config = PatchGeneratorConfig(z_level=z_level, log_every_steps=1)
    LogStage(log_config, generator, writer, torch.tensor([[-1., 1.], [1., 1.]])).run(TrainingContext(1, data))
    scalars = {call.args[0]: call.args[1] for call in writer.add_scalar.call_args_list}
    assert scalars["loss/critic_l1"] == data.critic_l1_loss.item()


def test_critic_l1_penalty_shrinks_large_opposite_scores():
    real = torch.randn(4, 1, 3, 3) * 0.1
    probes = PatchHyperplanes(fit_patch_hyperplanes(real, 0, count=2), z_level=0, patch_size=3)
    generator = PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=probes.patch_deviation_divisor.item())
    critic = PatchCritic("8/3 4/1")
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


@pytest.mark.parametrize("z_level", (0, 1, 11))
def test_training_step_cpu(z_level):
    run_training_step("cpu", z_level)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host required")
@pytest.mark.parametrize("z_level", (0, 1, 11))
def test_training_step_cuda(z_level):
    run_training_step("cuda", z_level)
