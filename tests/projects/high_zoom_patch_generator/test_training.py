from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.high_zoom_patch_generator.config import HighZoomConfig
from terrain_higan.projects.high_zoom_patch_generator.models import (
    HighZoomGenerator, CoarseCritic, DetailCritic, centered_patch_inputs, expand_parent,
)
from terrain_higan.projects.high_zoom_patch_generator.losses import conditional_mean_loss
from terrain_higan.projects.high_zoom_patch_generator.stages import StepData, TrainStage, LogStage, frozen_refinement
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes, sorted_hyperplane_loss
from terrain_higan.training.training_loop import TrainingContext


class RecordingRefiner(nn.Module):
    noise_shape = (9, 5, 5)
    asinh_scale = 2.

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.calls = []

    def forward(self, parent, mean, noise):
        self.calls.append((parent.requires_grad, mean.requires_grad, noise.clone()))
        raw = F.pixel_shuffle(noise, 3)[..., 2:12, 2:12]
        centered = raw - expand_parent(F.avg_pool2d(raw, 2))
        return expand_parent(parent) + centered * parent.std((2, 3), correction=0, keepdim=True) * self.weight


class RecordingProbes(RandomHyperplanes):
    def __init__(self, *, patch_size):
        super().__init__(patch_size=patch_size)
        self.inputs = []

    def forward(self, patches):
        self.inputs.append(patches.detach().clone())
        return super().forward(patches)


def test_reference_inference_is_detached_and_handles_flat_parents():
    refiner = RecordingRefiner()
    parent = torch.randn(4, 1, 5, 5, requires_grad=True)
    with torch.no_grad():
        parent[0] = 0.25
    first = frozen_refinement(refiner, parent)
    second = frozen_refinement(refiner, parent)
    assert not first.requires_grad
    assert all(not parent_grad and not mean_grad for parent_grad, mean_grad, _ in refiner.calls)
    assert not torch.equal(refiner.calls[0][2], refiner.calls[1][2])
    torch.testing.assert_close(F.avg_pool2d(first, 2), parent)
    torch.testing.assert_close(first[0], expand_parent(parent)[0])
    assert not torch.equal(first[1:], second[1:])
    assert refiner.weight.grad is None


def training_step(device="cpu", detail_weight=1., fine_hyperplane_weight=1., flat=False, config=None):
    torch.manual_seed(11)
    generator = HighZoomGenerator().to(device)
    coarse, detail = CoarseCritic().to(device), DetailCritic().to(device)
    refiner = RecordingRefiner().to(device)
    coarse_probes, fine_probes = RecordingProbes(patch_size=5).to(device), RecordingProbes(patch_size=10).to(device)
    if flat:
        with torch.no_grad():
            generator.final[-1].weight.zero_()
            generator.final[-1].bias.zero_()
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.01) for model in (generator, coarse, detail)]
    data = StepData()
    data.real_coarse = torch.randn(4, 1, 5, 5, device=device) * 0.2
    data.mean_context = data.real_coarse.mean((2, 3))
    before = [{name: value.clone() for name, value in model.state_dict().items()} for model in (generator, coarse, detail)]
    config = config or HighZoomConfig(detail_loss_weight=detail_weight, fine_hyperplane_loss_weight=fine_hyperplane_weight)
    TrainStage(generator, coarse, detail, refiner, coarse_probes, fine_probes, *optimizers, config,
               mean_divisor=0.2).run(TrainingContext(1, data))
    assert all(torch.isfinite(value) and not value.requires_grad for value in data.metrics.values())
    for model, previous in zip((generator, coarse, detail), before):
        assert any(not torch.equal(previous[key], value) for key, value in model.state_dict().items())
        assert all(parameter.grad is None for parameter in model.parameters())
    assert refiner.weight.grad is None and refiner.weight.item() == pytest.approx(0.1)
    assert not data.teacher.requires_grad
    torch.testing.assert_close(F.avg_pool2d(data.teacher, 2), data.parents)
    expected_total = (config.coarse_loss_weight * data.metrics["loss/coarse_generator"]
                      + config.detail_loss_weight * data.metrics["loss/detail_generator"]
                      + config.hyperplane_loss_weight * data.metrics["loss/coarse_hyperplane"]
                      + config.fine_hyperplane_loss_weight * data.metrics["loss/fine_hyperplane"]
                      + config.mean_loss_weight * data.metrics["loss/mean_control"]
                      + config.raw_std_loss_weight * data.metrics["loss/raw_std"])
    torch.testing.assert_close(data.metrics["loss/generator"], expected_total)
    scales = dict(sinh_scale=data.metrics["generator/sinh_scale"], output_scale=data.metrics["generator/output_scale"])
    torch.testing.assert_close(coarse_probes.inputs[0], centered_patch_inputs(data.parents, **scales)[0])
    torch.testing.assert_close(coarse_probes.inputs[1], centered_patch_inputs(data.real_coarse, **scales)[0])
    torch.testing.assert_close(fine_probes.inputs[0], centered_patch_inputs(data.patches, **scales)[0])
    torch.testing.assert_close(fine_probes.inputs[1], centered_patch_inputs(data.teacher, **scales)[0])
    for stage, reference in (("coarse", "real"), ("fine", "teacher")):
        scores = data.probe_scores[stage]
        expected = sorted_hyperplane_loss(scores["generated"], scores[reference])
        torch.testing.assert_close(data.metrics[f"loss/{stage}_hyperplane"], expected)
        if not flat:
            torch.testing.assert_close(scores[reference].mean(0), torch.zeros_like(scores[reference][0]), atol=1e-6, rtol=0)
            torch.testing.assert_close(scores[reference].std(0, correction=0), torch.ones_like(scores[reference][0]))
    return generator, coarse, detail, refiner, data


@pytest.mark.parametrize("weight", ["detail_weight", "fine_hyperplane_weight"])
def test_generator_loss_does_not_contaminate_either_critic(weight):
    first = training_step(**{weight: 0.})
    second = training_step(**{weight: 10.})
    for first_model, second_model in zip(first[1:3], second[1:3]):
        for before, after in zip(first_model.parameters(), second_model.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert any(not torch.equal(a, b) for a, b in zip(first[0].parameters(), second[0].parameters()))


def test_flat_generator_still_has_finite_training_gradients():
    *_, refiner, data = training_step(flat=True)
    assert not refiner.calls
    assert data.metrics["sampling/generated_flat_fraction"] == 1
    assert data.metrics["loss/raw_std"] == 1


def test_raw_std_target_updates_network_without_changing_output_scale():
    config = HighZoomConfig(coarse_loss_weight=0., detail_loss_weight=0., hyperplane_loss_weight=0.,
                            fine_hyperplane_loss_weight=0., mean_loss_weight=0., raw_std_loss_weight=1.)
    generator, *_, data = training_step(config=config)
    assert data.metrics["loss/generator"] == data.metrics["loss/raw_std"]
    assert generator.sinh_scale.item() == 0.
    assert generator.output_scale.item() == 0.


def test_mean_control_targets_post_sinh_deviation():
    config = HighZoomConfig(coarse_loss_weight=0., detail_loss_weight=0., hyperplane_loss_weight=0.,
                            fine_hyperplane_loss_weight=0., mean_loss_weight=1., raw_std_loss_weight=0.)
    generator, *_, data = training_step(config=config)
    deviation_means = data.fields.mean((2, 3)) - data.mean_context
    torch.testing.assert_close(deviation_means, data.mean_errors)
    expected = conditional_mean_loss(data.mean_errors, data.paired_mean_errors, divisor=0.2)
    torch.testing.assert_close(data.metrics["loss/generator"], expected)
    assert generator.sinh_scale.item() == 0.
    assert generator.output_scale.item() == 0.


def test_logging_cadence_probes_and_rng_are_independent():
    generator, coarse, _, refiner, data = training_step()
    config = HighZoomConfig(log_every_steps=2, image_every_steps=3)
    writer = Mock()
    logger = LogStage(config, generator, refiner, writer, asdict(load_elevation_normalization()))
    rng = torch.get_rng_state().clone()
    logger.run(TrainingContext(1, data))
    assert not writer.mock_calls
    logger.run(TrainingContext(2, data))
    assert writer.add_scalar.called and not writer.add_image.called
    scalars = {call.args[0]: call.args[1] for call in writer.add_scalar.call_args_list}
    for name in ("sinh_scale", "sinh_multiplier", "output_scale", "output_multiplier"):
        assert scalars[f"generator/{name}"] == data.metrics[f"generator/{name}"].item()
    assert not any(call.args[0].startswith("probes/") for call in writer.add_histogram.call_args_list)
    writer.reset_mock()
    logger.run(TrainingContext(3, data))
    images = {call.args[0]: call.args[1] for call in writer.add_image.call_args_list}
    assert set(images) == {"images/generated_terrain", "images/generated_patches_normalized",
                           "images/coarse_structure_comparison", "images/fine_detail_comparison"}
    histograms = {call.args[0]: call.args[1] for call in writer.add_histogram.call_args_list}
    for stage, populations in data.probe_scores.items():
        for population, scores in populations.items():
            for index in range(scores.shape[1]):
                torch.testing.assert_close(histograms[f"probes/{stage}/{index}/{population}"], scores[:, index])
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.cuda
def test_two_critic_step_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    training_step("cuda:0")


@pytest.mark.cuda
def test_sustained_training_recovers_underpowered_coarse_variation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = "cuda:0"
    torch.manual_seed(11)
    generator, coarse, detail = HighZoomGenerator().to(device), CoarseCritic().to(device), DetailCritic().to(device)
    with torch.no_grad():
        generator.final[-1].weight.mul_(0.05)
    refiner = RecordingRefiner().to(device)
    coarse_probes, fine_probes = RandomHyperplanes(patch_size=5).to(device), RandomHyperplanes(patch_size=10).to(device)
    optimizers = [torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0., 0.9))
                  for model in (generator, coarse, detail)]
    trainer = TrainStage(generator, coarse, detail, refiner, coarse_probes, fine_probes,
                         *optimizers, HighZoomConfig(), mean_divisor=0.00865)
    means = torch.zeros(32, 1, device=device)
    rng = torch.Generator(device=device).manual_seed(91)
    noise = torch.randn(128, 1, 34, 34, device=device, generator=rng)

    @torch.no_grad()
    def preview_std():
        fields = generator(noise, torch.zeros(128, 1, device=device))
        return F.avg_pool2d(fields[..., 4:14, 4:14], 2).std((2, 3), correction=0).mean()

    initial_std = preview_std()
    recent_generated, recent_reference = [], []
    for step in range(1, 1001):
        reference = torch.randn(32, 1, 5, 5, device=device) * 0.02
        reference = reference - reference.mean((2, 3), keepdim=True)
        data = StepData()
        data.real_coarse, data.mean_context = reference, means
        trainer.run(TrainingContext(step, data))
        refiner.calls.clear()
        if step > 750:
            recent_generated.append(data.parents.std((2, 3), correction=0).mean())
            recent_reference.append(reference.std((2, 3), correction=0).mean())
    final_std = preview_std()
    assert torch.isfinite(final_std) and final_std > initial_std * 50
    ratio = torch.stack(recent_generated).mean() / torch.stack(recent_reference).mean()
    assert 0.5 < ratio < 2.0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_trainer_requires_explicit_cuda(device):
    from terrain_higan.projects.high_zoom_patch_generator.train import train_high_zoom_generator
    with pytest.raises(ValueError, match="explicitly selected CUDA"):
        train_high_zoom_generator(HighZoomConfig(device=device))


@pytest.mark.cuda
@pytest.mark.export
@pytest.mark.parametrize("fail_export", [False, True])
def test_full_cuda_training_uses_frozen_refiner_and_safe_publication(tmp_path, monkeypatch, fail_export):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from terrain_higan.projects.high_zoom_patch_generator import train
    from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner
    from terrain_higan.projects.stochastic_patch_refiner.export import save_generator

    source = tmp_path / "maps"
    source.mkdir()
    maps = np.random.default_rng(4).normal(size=(24, 1, 12, 12)).astype(np.float32) * 0.1
    maps[:2] = 0.25
    np.save(source / "maps_000000.npy", maps)
    refiner_path = tmp_path / "refiner.pt"
    save_generator(PatchRefiner(), refiner_path, normalization=asdict(load_elevation_normalization()))
    config = HighZoomConfig(predecessor_dir=source, source_map_size=12, refiner_path=refiner_path,
                           candidates_per_batch=12, patches_per_batch=4, calibration_samples=24,
                           num_steps=2, log_every_steps=1, image_every_steps=1,
                           checkpoint_every_steps=10, preview_count=2, run_name="smoke",
                           model_dir=tmp_path / "models", run_root=tmp_path / "runs")
    loaded_refiners = []
    actual_load, actual_export = train.load_refiner, train.export_generator

    def checked_load(*args, **kwargs):
        refiner = actual_load(*args, **kwargs)
        loaded_refiners.append((refiner, {key: value.clone() for key, value in refiner.state_dict().items()}))
        return refiner

    previous = config.model_run_dir.parent / "previous"
    previous.mkdir(parents=True)
    latest = config.model_run_dir.parent / "latest"
    latest.symlink_to(previous.name, target_is_directory=True)

    def checked_export(generator, directory, **kwargs):
        if directory == config.model_run_dir:
            assert latest.resolve() == previous
            state = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=True)
            assert state["step"] == 2
            assert all(optimizer["state"] for optimizer in state["optimizers"].values())
            assert (directory / "generator.pt").exists()
            assert state["provenance"]["refiner"]["sha256"]
            if fail_export:
                raise RuntimeError("simulated final export failure")
        return actual_export(generator, directory, **kwargs)

    monkeypatch.setattr(train, "load_refiner", checked_load)
    monkeypatch.setattr(train, "export_generator", checked_export)
    if fail_export:
        with pytest.raises(RuntimeError, match="simulated final export"):
            train.train_high_zoom_generator(config)
        assert latest.resolve() == previous
        assert not (config.model_run_dir / "generator.pt2").exists()
    else:
        paths = train.train_high_zoom_generator(config)
        assert all(path.exists() for path in paths.values())
        assert latest.resolve() == config.model_run_dir
    for refiner, before in loaded_refiners:
        assert all(not parameter.requires_grad and parameter.grad is None for parameter in refiner.parameters())
        for key, value in refiner.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    events = EventAccumulator(str(config.run_dir)).Reload()
    assert events.Scalars("loss/detail_generator")[-1].step == 2
    assert events.Scalars("preservation/teacher_parent_max_error")[-1].value < 1e-5
    assert set(events.Tags()["images"]) == {"images/generated_terrain", "images/generated_patches_normalized",
                                           "images/coarse_structure_comparison", "images/fine_detail_comparison"}
    assert "probes/coarse/0/real" in events.Tags()["histograms"]
    assert "probes/fine/0/teacher" in events.Tags()["histograms"]
    assert events.Scalars("loss/fine_hyperplane")[-1].step == 2
    for tag in ("probes/coarse/0/real", "probes/fine/0/teacher"):
        histogram = events.Histograms(tag)[-1].histogram_value
        mean = histogram.sum / histogram.num
        variance = histogram.sum_squares / histogram.num - mean**2
        assert mean == pytest.approx(0., abs=1e-6)
        assert variance == pytest.approx(1., abs=1e-6)
