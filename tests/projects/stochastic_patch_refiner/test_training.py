from dataclasses import replace
import json
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.config import PatchRefinerConfig
from terrain_higan.projects.stochastic_patch_refiner.data import SelectPatchesStage
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner, PatchCritic, prepare_parent
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.stochastic_patch_refiner.stages import CheckpointStage, StepData, TrainStage, LogStage
from terrain_higan.training.training_loop import TrainingContext
from terrain_higan.training.response_scalars import (
    create_generator_optimizer, restore_scalar_parameters, save_scalar_parameters, scalar_parameters,
)


def test_selection_excludes_flat_targets_and_flat_parents_and_builds_pairs():
    config = PatchRefinerConfig(candidates_per_batch=5, patches_per_batch=2)
    candidates = torch.zeros(5, 1, 10, 10)
    candidates[1] = 0.5
    candidates[2, :, ::2] = 1
    candidates[2, :, 1::2] = -1
    candidates[3] = torch.arange(100.).reshape(1, 10, 10) / 100
    candidates[4] = candidates[3] * 2 + 0.5
    data = StepData()
    data.candidate_patches = candidates
    SelectPatchesStage(config, torch.tensor([[-2., 2.], [1., 1.]])).run(TrainingContext(1, data))
    parent = data.parent_inputs
    torch.testing.assert_close(parent.patch, F.avg_pool2d(data.real_patches, 2))
    torch.testing.assert_close(parent.mean, parent.patch.mean((2, 3)))
    torch.testing.assert_close(data.real_patches.flatten(1).sort().values.sort(dim=0).values,
                               candidates[3:].flatten(1).sort().values.sort(dim=0).values)
    torch.testing.assert_close(parent.std, parent.patch.std((2, 3), correction=0, keepdim=True))


def test_selection_reports_insufficient_nonflat_candidates():
    config = PatchRefinerConfig(candidates_per_batch=3, patches_per_batch=2)
    data = StepData()
    data.candidate_patches = torch.zeros(3, 1, 10, 10)
    with pytest.raises(ValueError, match="Only 0 nonflat z10 targets with nonflat parents"):
        SelectPatchesStage(config, torch.tensor([[-2., 2.], [1., 1.]])).run(TrainingContext(1, data))


def training_step(device="cpu", hyperplane_weight=1.):
    torch.manual_seed(10)
    generator = PatchRefiner().to(device)
    critic, probes = PatchCritic().to(device), RandomHyperplanes(patch_size=10).to(device)
    gopt = torch.optim.SGD(generator.parameters(), lr=0.01)
    copt = torch.optim.SGD(critic.parameters(), lr=0.01)
    data = StepData()
    data.real_patches = torch.randn(4, 1, 10, 10, device=device) * 0.1
    data.real_patches[0] = torch.arange(100., device=device).reshape(1, 10, 10) * 1e-6
    parents = F.avg_pool2d(data.real_patches, 2)
    data.parent_inputs = prepare_parent(parents, *patch_std_mean(parents))
    before_g = [p.detach().clone() for p in generator.parameters()]
    before_c = [p.detach().clone() for p in critic.parameters()]
    before_scalars = [p.detach().clone() for p in scalar_parameters(generator).values()]
    before_scale = generator.output_log_scale.weight.detach().clone()
    config = PatchRefinerConfig(hyperplane_loss_weight=hyperplane_weight)
    critic_inputs, probe_inputs = [], []
    critic_hook = critic.register_forward_pre_hook(lambda _, args: critic_inputs.append(args))
    probe_hook = probes.register_forward_pre_hook(lambda _, args: probe_inputs.append(args[0]))
    TrainStage(generator, critic, probes, gopt, copt, config).run(TrainingContext(1, data))
    critic_hook.remove()
    probe_hook.remove()
    candidate, coarse, _, _, parent_mean, parent_log_std = critic_inputs[0]
    assert candidate is probe_inputs[0]
    real_coarse, fake_coarse = coarse.chunk(2)
    assert torch.equal(real_coarse, data.parent_inputs.normalized)
    assert torch.equal(fake_coarse, real_coarse)
    for context, expected in ((parent_mean, data.parent_inputs.mean), (parent_log_std, data.parent_inputs.log_std)):
        assert all(torch.equal(part, expected) for part in context.chunk(2))
    expected_loss = (data.metrics["loss/generator_adversarial"]
                     + hyperplane_weight * data.metrics["loss/generator_hyperplane"])
    torch.testing.assert_close(data.metrics["loss/generator"], expected_loss)
    assert all(torch.isfinite(value) and not value.requires_grad for value in data.metrics.values())
    assert any(not torch.equal(before, after) for before, after in zip(before_g, generator.parameters()))
    assert any(not torch.equal(before, after) for before, after in zip(before_c, critic.parameters()))
    assert all(not torch.equal(before, after) for before, after in zip(before_scalars, scalar_parameters(generator).values()))
    assert not torch.equal(before_scale, generator.output_log_scale.weight)
    assert all(p.grad is None for p in (*generator.parameters(), *critic.parameters()))
    torch.testing.assert_close(F.avg_pool2d(data.generated, 2), parents, rtol=1e-5, atol=2e-6)
    return generator, critic, data


def test_generator_loss_does_not_contaminate_critic_update():
    first_g, first_c, _ = training_step(hyperplane_weight=0.)
    second_g, second_c, _ = training_step(hyperplane_weight=10.)
    for first, second in zip(first_c.parameters(), second_c.parameters()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert any(not torch.equal(first, second) for first, second in zip(first_g.parameters(), second_g.parameters()))


@pytest.mark.cuda
def test_training_step_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    training_step("cuda:0")


def test_checkpoint_carries_response_scalars_across_runs(tmp_path):
    config = PatchRefinerConfig(device="cpu", model_dir=tmp_path, run_name="first", checkpoint_every_steps=1)
    generator, critic = PatchRefiner(), PatchCritic()
    with torch.no_grad():
        generator.output_response.vs.fill_(0.5)
    optimizer = create_generator_optimizer(generator, learning_rate=0.01, scalar_learning_rate=0.02)
    scalars = tuple(scalar_parameters(generator).values())
    assert tuple(optimizer.param_groups[1]["params"]) == scalars
    assert optimizer.param_groups[1]["lr"] == 0.02
    assert any(param is generator.output_log_scale.weight for param in optimizer.param_groups[0]["params"])
    stage = CheckpointStage(config, generator, critic, optimizer, torch.optim.Adam(critic.parameters()),
                            {"mean_m": 0., "std_m": 1.})
    stage.run(TrainingContext(1, StepData()))
    next_run = replace(config, run_name="second")
    restored = PatchRefiner()
    assert restore_scalar_parameters(restored, next_run.scalar_cache_path) == config.scalar_cache_path
    assert restored.output_response.vs.item() == 0.5
    with torch.no_grad():
        generator.output_response.vs.fill_(float("nan"))
    save_scalar_parameters(generator, config.scalar_cache_path)
    assert json.loads(config.scalar_cache_path.read_text())["vs"] == 0.5
    config.scalar_cache_path.unlink()
    expected_checkpoint = config.model_run_dir / "generator.pt"
    assert restore_scalar_parameters(restored, next_run.scalar_cache_path) == expected_checkpoint


def test_logging_intervals_and_fixed_noise_do_not_consume_training_rng():
    generator, _, data = training_step()
    config = PatchRefinerConfig(log_every_steps=2, image_every_steps=3)
    writer = Mock()
    logger = LogStage(config, generator, writer, {"mean_m": -2000., "std_m": 2400.})
    rng = torch.get_rng_state().clone()
    logger.run(TrainingContext(1, data))
    assert not writer.mock_calls
    assert torch.equal(rng, torch.get_rng_state())
    logger.run(TrainingContext(2, data))
    assert writer.add_scalar.called and writer.add_histogram.called
    assert not writer.add_image.called
    assert not any(call.args[0].startswith("probes/") for call in writer.add_histogram.call_args_list)
    writer.reset_mock()
    logger.run(TrainingContext(3, data))
    assert writer.add_image.call_count == 6
    histograms = {call.args[0]: call.args[1] for call in writer.add_histogram.call_args_list}
    expected_tags = {f"probes/{index}/{population}" for index in range(data.real_probe_scores.shape[1])
                     for population in ("real", "generated")}
    assert set(histograms) == expected_tags
    for population, scores in (("real", data.real_probe_scores), ("generated", data.generated_probe_scores)):
        for index in range(scores.shape[1]):
            values = histograms[f"probes/{index}/{population}"]
            assert values.shape == (len(data.parent_inputs.patch),)
            torch.testing.assert_close(values, scores[:, index], rtol=0, atol=0)
    # Reordering patches preserves each population's value distribution.
    data.generated_probe_scores = data.generated_probe_scores.flip(0)
    data.real_probe_scores = data.real_probe_scores.roll(1, 0)
    writer.reset_mock()
    logger.run(TrainingContext(3, data))
    repeated = {call.args[0]: call.args[1] for call in writer.add_histogram.call_args_list}
    for tag in expected_tags:
        torch.testing.assert_close(repeated[tag].sort().values, histograms[tag].sort().values)
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_requires_explicit_cuda_index(device):
    from terrain_higan.projects.stochastic_patch_refiner.train import train_patch_refiner
    with pytest.raises(ValueError, match="explicitly selected CUDA"):
        train_patch_refiner(PatchRefinerConfig(device=device))


@pytest.mark.parametrize("fail_export", [False, True])
@pytest.mark.cuda
@pytest.mark.export
def test_full_shard_training_and_publication(tmp_path, monkeypatch, fail_export):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import json
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from terrain_higan.projects.stochastic_patch_refiner import train
    from terrain_higan.projects.stochastic_patch_refiner.export import load_generator
    from terrain_higan import dataset_stats

    original_stats = dataset_stats.load_dataset_stats

    def shared_units_only(z_level):
        assert z_level == 0, "Refiner training must not load z10 normalization divisors"
        return original_stats(z_level)

    monkeypatch.setattr(dataset_stats, "load_dataset_stats", shared_units_only)

    config = PatchRefinerConfig(
        candidates_per_batch=8, patches_per_batch=4, num_steps=2,
        checkpoint_every_steps=10, image_every_steps=1, log_every_steps=1, preview_count=2,
        base_dir=tmp_path / "shards", analysis_dir=tmp_path / "stats",
        model_dir=tmp_path / "models", run_root=tmp_path / "runs", run_name="smoke",
    )
    shard_dir = config.base_dir / "z10/10x10"
    shard_dir.mkdir(parents=True)
    real = torch.randn(24, 1, 10, 10) * 100
    real[:4] = 100
    real.numpy().tofile(shard_dir / "shard-000.bin")
    pdf_dir = config.analysis_dir / "z10"
    pdf_dir.mkdir(parents=True)
    torch.save(torch.tensor([[-3., 3.], [1., 1.]]), pdf_dir / "patch_mean_pdf.pt")
    previous = config.model_dir / "previous"
    previous.mkdir(parents=True)
    latest = config.model_dir / "latest"
    latest.symlink_to(previous.name, target_is_directory=True)
    original_export = train.export_generator

    def checked_export(model, directory, *, normalization):
        if directory == config.model_run_dir:
            state = torch.load(directory / "training_state.pt", weights_only=True, map_location="cpu")
            assert state["step"] == 2
            assert state["critic"] and state["generator_optimizer"]["state"]
            assert latest.resolve() == previous
            eager = load_generator(directory / "generator.pt")
            for name, value in model.state_dict().items():
                torch.testing.assert_close(eager.state_dict()[name], value.cpu())
            if fail_export:
                raise RuntimeError("simulated final export failure")
        return original_export(model, directory, normalization=normalization)

    monkeypatch.setattr(train, "export_generator", checked_export)
    if fail_export:
        with pytest.raises(RuntimeError, match="simulated final"):
            train.train_patch_refiner(config)
        assert latest.resolve() == previous
        assert not (config.model_run_dir / "generator.pt2").exists()
    else:
        paths = train.train_patch_refiner(config)
        assert all(path.exists() for path in paths.values())
        assert latest.resolve() == config.model_run_dir
        assert json.loads(paths["metadata"].read_text())["training_z_levels"] == [10]
    events = EventAccumulator(str(config.run_dir)).Reload()
    assert events.Scalars("loss/generator_hyperplane")[-1].step == 2
    assert events.Scalars("diversity/fixed_parent_rms")[-1].value > 0
    assert "images/generated_b" in events.Tags()["images"]
    assert "images/local_comparison" in events.Tags()["images"]
    assert "images/residual_comparison" in events.Tags()["images"]
    assert "candidates/generated_asinh" in events.Tags()["histograms"]
    assert "elevations/log_std" in events.Tags()["histograms"]
    histogram_tags = events.Tags()["histograms"]
    assert not any(tag.startswith(("loss/", "hyperplanes/")) for tag in histogram_tags)
    probe_indices = {tag.split("/")[1] for tag in histogram_tags if tag.startswith("probes/")}
    assert probe_indices
    for index in probe_indices:
        for population in ("real", "generated"):
            histogram = events.Histograms(f"probes/{index}/{population}")[-1]
            assert histogram.step == 2
            assert histogram.histogram_value.num == config.patches_per_batch
