from dataclasses import asdict
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.nn import functional as F

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.patch_refiner_router.export import save_router
from terrain_higan.projects.patch_refiner_router.models import PatchRefinerRouter
from terrain_higan.projects.stochastic_patch_refiner.config import PatchRefinerConfig
from terrain_higan.projects.stochastic_patch_refiner.export import load_generator, save_generator
from terrain_higan.projects.stochastic_patch_refiner.main_data import route_parents
from terrain_higan.projects.stochastic_patch_refiner.main_stages import MainLogStage, MainStepData, MainTrainStage, weighted_projection_loss
from terrain_higan.projects.stochastic_patch_refiner.models import PatchCritic, PatchRefiner, expand_parent, prepare_parent
from terrain_higan.projects.stochastic_patch_refiner.stages import critic_interpolation_loss
from terrain_higan.projects.stochastic_patch_refiner.train import _train_main_refiner
from terrain_higan.training.training_loop import TrainingContext


def test_routing_uses_mean_in_meters_and_only_calls_router_in_transition():
    normalization = dict(mean_m=-2000., std_m=2400.)
    meters = torch.tensor([-1000., -500., -200., 0., 50., 100., 350.])[:, None, None, None].repeat(1, 1, 5, 5)
    shape = torch.arange(-12, 13, dtype=torch.float32).reshape(1, 1, 5, 5)
    parents = (meters + shape - normalization["mean_m"]) / normalization["std_m"]
    router = Mock(return_value=torch.tensor([0.1, 0.4, 0.9]))
    weights, below, above = route_parents(parents, router, normalization)
    torch.testing.assert_close(weights, torch.tensor([0., 0., 0.2, 0.8, 1., 1., 1.]))
    assert below.tolist() == [True, True, False, False, False, False, False]
    assert above.tolist() == [False, False, False, False, False, True, True]
    torch.testing.assert_close(router.call_args.args[0], parents[2:5])


def test_interpolation_scales_each_eligible_pair_by_its_routing_weight():
    real = torch.ones(2, 1, 2, 2, requires_grad=True)
    fake = torch.zeros_like(real, requires_grad=True)
    real_scores = torch.ones(2, 1, requires_grad=True)
    fake_scores = torch.zeros(2, 1, requires_grad=True)
    neighbors = torch.tensor([[-2.], [-1.], [0.], [0.]], requires_grad=True)
    critic = Mock(return_value=neighbors)
    weights = torch.tensor([0.25, 1.])
    with patch.object(torch, "rand_like", return_value=torch.ones(2, 1) / 2):
        loss = critic_interpolation_loss(critic, lambda x: x, real, fake, real_scores, fake_scores, (),
                                         weights=weights, batch_size=4)
    torch.testing.assert_close(loss, torch.tensor((0.25 * 1.0 + 1.0 * 0.5) / 4))
    toward, away = critic.call_args.args[0].chunk(2)
    torch.testing.assert_close(toward, -away)
    loss.backward()
    torch.testing.assert_close(neighbors.grad[:, 0], torch.tensor([-0.25 / 8, -1 / 8, 0., 0.]))
    assert all(value.grad is None for value in (real, fake, real_scores, fake_scores))


def test_weighted_hyperplanes_match_empirical_quantiles():
    generated = torch.tensor([[0.], [2.]], requires_grad=True)
    reference = torch.tensor([[3.], [1.]], requires_grad=True)
    weights = torch.tensor([0.75, 0.25])
    loss = weighted_projection_loss(generated, reference, weights, batch_size=2)
    torch.testing.assert_close(loss, torch.tensor(2.5))
    loss.backward()
    assert generated.grad is not None and reference.grad is None


def test_main_step_pairs_both_interpolations_and_skips_inactive_critic():
    config = PatchRefinerConfig(z_level=11, source="main")
    student = PatchRefiner(11)
    critics = {name: PatchCritic() for name in ("predecessor", "fabdem")}
    teachers = {"predecessor": object(), "fabdem": object()}
    copts = {name: torch.optim.Adam(critic.parameters()) for name, critic in critics.items()}
    stage = MainTrainStage(config, student, critics, teachers, None,
                           torch.optim.Adam(student.parameters()), copts)
    parents = torch.arange(75.).reshape(3, 1, 5, 5) / 100
    pattern = torch.tensor([[1., -1.], [1., -1.]]).tile(5, 5)

    def target(teacher, patches):
        scale = 1. if teacher is teachers["predecessor"] else 2.
        return expand_parent(patches) + scale * pattern * patch_std_mean(patches)[0]

    def train_step(weights, step):
        data = MainStepData()
        data.parent = prepare_parent(parents, *patch_std_mean(parents))
        data.fabdem_weight = weights
        data.below, data.above = weights == 0, weights == 1
        with (patch("terrain_higan.projects.stochastic_patch_refiner.main_stages.frozen_refinement", side_effect=target),
              patch("terrain_higan.projects.stochastic_patch_refiner.main_stages.critic_interpolation_loss",
                    wraps=critic_interpolation_loss) as interpolate):
            stage.run(TrainingContext(step, data))
        torch.testing.assert_close(F.avg_pool2d(data.generated, 2), parents)
        return interpolate.call_args_list

    calls = train_step(torch.tensor([0., 0.3, 1.]), 1)
    for index, (name, weights) in enumerate((("predecessor", [1., 0.7]), ("fabdem", [0.3, 1.]))):
        call = calls[index]
        assert call.args[0] is critics[name]
        expected = ((index + 1) * pattern).expand_as(call.args[2])
        torch.testing.assert_close(call.args[2], expected)
        torch.testing.assert_close(call.kwargs["weights"], torch.tensor(weights))
    previous = [param.detach().clone() for param in critics["fabdem"].parameters()]
    calls = train_step(torch.zeros(3), 2)
    assert len(calls) == 1 and calls[0].args[0] is critics["predecessor"]
    assert all(torch.equal(a, b) for a, b in zip(previous, critics["fabdem"].parameters()))


def test_main_previews_keep_parents_teacher_targets_and_noise_fixed():
    config = PatchRefinerConfig(z_level=11, source="main", num_steps=2, preview_count=3)
    writer = Mock()
    logger = MainLogStage(config, PatchRefiner(11), {"predecessor": PatchRefiner(10).eval(),
                                                    "fabdem": PatchRefiner(11).eval()},
                          writer, asdict(load_elevation_normalization()))
    parents = torch.arange(125., dtype=torch.float32).view(5, 1, 5, 5) / 100
    data = MainStepData()
    data.parent = prepare_parent(parents, *patch_std_mean(parents))
    data.fabdem_weight = torch.tensor([0., 0.2, 0.7, 1., 1.])
    data.below, data.above = data.fabdem_weight == 0, data.fabdem_weight == 1
    rng = torch.get_rng_state().clone()
    with patch("terrain_higan.projects.stochastic_patch_refiner.main_stages.main_comparison_images",
               return_value={}) as render:
        logger.run(TrainingContext(1, data))
        next_parents = parents + 10
        data.parent = prepare_parent(next_parents, *patch_std_mean(next_parents))
        logger.run(TrainingContext(2, data))
    assert torch.equal(rng, torch.get_rng_state())
    assert render.call_count == 2
    first, second = render.call_args_list
    torch.testing.assert_close(first.args[0], parents[[0, 1, 3]])
    torch.testing.assert_close(first.kwargs["fabdem_weight"], torch.tensor([0., 0.2, 1.]))
    for first_tensor, second_tensor in zip(first.args, second.args, strict=True):
        torch.testing.assert_close(first_tensor, second_tensor)


@pytest.mark.export
def test_main_training_uses_map_pdf_and_publishes_both_critics(tmp_path):
    normalization = asdict(load_elevation_normalization())
    config = PatchRefinerConfig(
        z_level=11, source="main", device="cpu", model_dir=tmp_path / "models", run_root=tmp_path / "runs",
        maps_dir=tmp_path / "maps", input_map_size=8, candidates_per_batch=8, patches_per_batch=4,
        calibration_sample_size=8, num_steps=2,
    )
    assert config.predecessor_name == "z10"
    for path, zoom in ((config.predecessor_refiner_path, 10), (config.fabdem_refiner_path, 11)):
        save_generator(PatchRefiner(zoom), path, normalization=normalization)
    config.router_path.parent.mkdir(parents=True)
    router = PatchRefinerRouter(structure_vs=1, structure_vh=1)
    save_router(router, config.router_path, z_level=11, normalization=normalization)
    maps = config.maps_dir / "z10"
    maps.mkdir(parents=True)
    values = torch.linspace(-0.2, 0.2, 64).reshape(1, 1, 8, 8)
    offsets = torch.linspace(0.2, 1.4, 16)[:, None, None, None]
    np.save(maps / "maps_0000.npy", (values + offsets).numpy())
    artifacts = _train_main_refiner(config, torch.device("cpu"), normalization)
    assert all(path.is_file() for path in artifacts.values())
    assert load_generator(artifacts["checkpoint"]).z_level == 11
    assert (config.model_level_dir / "latest").resolve() == config.model_run_dir
    assert (config.model_run_dir / "z11_input_map_patch_mean_pdf.pt").is_file()
    state = torch.load(config.model_run_dir / "training_state.pt", weights_only=True)
    assert state["step"] == 2
    assert set(state["critic"]) == set(state["critic_optimizer"]) == {"predecessor", "fabdem"}
    events = EventAccumulator(str(config.run_dir)).Reload()
    for name in ("predecessor", "fabdem"):
        assert events.Scalars(f"loss/{name}/critic_interpolation")[-1].step == 2
    hyperplane = events.Scalars("loss/generator_hyperplane")[-1]
    assert hyperplane.step == 2 and hyperplane.value > 0
    adversarial = events.Scalars("loss/generator_adversarial")[-1].value
    parent_mean = events.Scalars("loss/generator_parent_mean")[-1].value
    assert events.Scalars("loss/generator")[-1].value == pytest.approx(
        adversarial + config.hyperplane_loss_weight * hyperplane.value + config.parent_mean_loss_weight * parent_mean
    )
    assert events.Scalars("diversity/fixed_parent_rms")[-1].step == 2
    for name in ("parent", "generated_a", "generated_b", "local_comparison", "residual_comparison"):
        assert events.Images(f"images/{name}")[-1].step == 2
