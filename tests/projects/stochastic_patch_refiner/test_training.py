import json
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.config import PatchRefinerConfig
from terrain_higan.projects.stochastic_patch_refiner.data import SelectPatchesStage
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner, PatchCritic, expand_parent, prepare_parent
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes
from terrain_higan.projects.stochastic_patch_refiner.stages import CheckpointStage, StepData, TrainStage, LogStage
from terrain_higan.training.training_loop import TrainingContext
from terrain_higan.training.patch_calibration import load_patch_calibration


@pytest.mark.parametrize("augment", [False, True])
def test_selection_keeps_previously_flat_targets_and_pairs_noisy_parents(augment):
    config = PatchRefinerConfig(candidates_per_batch=5, patches_per_batch=5, augment_real_patches=augment)
    candidates = torch.zeros(5, 1, 10, 10)
    candidates[1] = 0.5
    candidates[2, :, ::2] = 1
    candidates[2, :, 1::2] = -1
    candidates[3] = torch.arange(100.).reshape(1, 10, 10) / 100
    candidates[4] = candidates[3] * 2 + 0.5
    data = StepData()
    data.candidate_patches = candidates
    selector = SelectPatchesStage(config, torch.tensor([[-2., 2.], [1., 1.]]), noise_std=0.001 / 2400)
    selector.run(TrainingContext(1, data))
    parent = data.parent_inputs
    torch.testing.assert_close(parent.patch, F.avg_pool2d(data.real_patches, 2))
    torch.testing.assert_close(parent.mean, parent.patch.mean((2, 3)))
    torch.testing.assert_close(data.real_patches.flatten(1).sort().values.sort(dim=0).values,
                               candidates.double().flatten(1).sort().values.sort(dim=0).values, atol=2e-6, rtol=0)
    torch.testing.assert_close(parent.std, parent.patch.std((2, 3), correction=0, keepdim=True))
    assert (parent.std > 0).all()


def test_selection_can_train_on_an_entirely_flat_candidate_batch():
    config = PatchRefinerConfig(z_level=1, candidates_per_batch=3, patches_per_batch=2)
    data = StepData()
    data.candidate_patches = torch.ones(3, 1, 4, 4)
    selector = SelectPatchesStage(config, torch.tensor([[-2., 2.], [1., 1.]]), noise_std=0.001 / 2400)
    selector.run(TrainingContext(1, data))
    assert len(data.real_patches) == 2
    assert (data.parent_inputs.std > 0).all()
    torch.testing.assert_close(data.parent_inputs.normalized.std((2, 3), correction=0),
                               torch.ones(2, 1, dtype=torch.float64))


def training_step(device="cpu", hyperplane_weight=1., parent_mean_weight=1.):
    torch.manual_seed(10)
    generator = PatchRefiner(residual_vs=1.5, residual_vh=3).to(device)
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
    before_vs, before_vh = generator.residual_vs.clone(), generator.residual_vh.clone()
    config = PatchRefinerConfig(hyperplane_loss_weight=hyperplane_weight, parent_mean_loss_weight=parent_mean_weight)
    critic_inputs, probe_inputs = [], []
    critic_hook = critic.register_forward_pre_hook(lambda _, args: critic_inputs.append(args))
    probe_hook = probes.register_forward_pre_hook(lambda _, args: probe_inputs.append(args[0]))
    generator_outputs = []
    original = generator.forward_prepared

    def capture_generated(*args, **kwargs):
        result = original(*args, **kwargs)
        generator_outputs.append(result)
        return result

    with patch.object(generator, "forward_prepared", side_effect=capture_generated):
        TrainStage(generator, critic, probes, gopt, copt, config).run(TrainingContext(1, data))
    critic_hook.remove()
    probe_hook.remove()
    eligible = (data.fake_scores < data.real_scores).flatten()
    assert len(critic_inputs) == 1 + int(eligible.any())
    assert len(probe_inputs) == len(generator_outputs) == 1
    _, generated_si_residual, block_means = generator_outputs[0]
    residuals, coarse, parent_mean, parent_log_std = critic_inputs[0]
    assert residuals is probe_inputs[0]
    real, fake = residuals.chunk(2)
    linear_si_residual = (data.real_patches - parents.repeat_interleave(2, -2).repeat_interleave(2, -1)) / data.parent_inputs.std
    torch.testing.assert_close(real, 1.5 * torch.asinh(3 * linear_si_residual))
    torch.testing.assert_close(fake, generator.normalize_si_residual(generated_si_residual))
    real_coarse, fake_coarse = coarse.chunk(2)
    assert torch.equal(real_coarse, data.parent_inputs.normalized)
    assert torch.equal(fake_coarse, real_coarse)
    for context, expected in ((parent_mean, data.parent_inputs.mean), (parent_log_std, data.parent_inputs.log_std)):
        assert all(torch.equal(part, expected) for part in context.chunk(2))
    correction_loss = data.metrics["loss/generator_parent_mean"]
    torch.testing.assert_close(correction_loss, block_means.square().mean())
    torch.testing.assert_close(data.residual_block_means, block_means)
    assert not data.residual_block_means.requires_grad
    expected_loss = (data.metrics["loss/generator_adversarial"]
                     + hyperplane_weight * data.metrics["loss/generator_hyperplane"]
                     + parent_mean_weight * correction_loss)
    torch.testing.assert_close(data.metrics["loss/generator"], expected_loss)
    metrics = data.metrics
    expected_critic_loss = (metrics["loss/critic_adversarial"]
                            + config.critic_center_loss_weight * metrics["loss/critic_center"]
                            + config.critic_l1_loss_weight * metrics["loss/critic_l1"]
                            + config.critic_interpolation_loss_weight * metrics["loss/critic_interpolation"])
    torch.testing.assert_close(metrics["loss/critic"], expected_critic_loss)
    assert all(torch.isfinite(value) and not value.requires_grad for value in data.metrics.values())
    assert any(not torch.equal(before, after) for before, after in zip(before_g, generator.parameters()))
    assert any(not torch.equal(before, after) for before, after in zip(before_c, critic.parameters()))
    assert torch.equal(generator.residual_vs, before_vs)
    assert torch.equal(generator.residual_vh, before_vh)
    assert all(p.grad is None for p in (*generator.parameters(), *critic.parameters()))
    torch.testing.assert_close(F.avg_pool2d(data.generated, 2), parents, rtol=1e-5, atol=2e-6)
    return generator, critic, data


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_critic_interpolation_preserves_parent_and_orders_scores_around_fake(device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    generator = PatchRefiner(z_level=1, residual_vs=1.5, residual_vh=3).to(device)
    critic = PatchCritic(generator.patch_size).to(device)
    stage = TrainStage(generator, critic, None, None, None, PatchRefinerConfig(z_level=1))
    parent = torch.arange(16., device=device).reshape(4, 1, 2, 2)
    prepared = prepare_parent(parent, *patch_std_mean(parent))
    conditioning = (prepared.normalized, prepared.mean, prepared.log_std)
    pattern = torch.tensor([[1., -1.], [-2., 2.]], device=device).tile(2, 2)
    fake = (torch.arange(1., 5., device=device)[:, None, None, None] * pattern).requires_grad_()
    real = (fake.detach() * -2).requires_grad_()
    real_scores = torch.tensor([[-1.], [0.], [3.], [4.]], device=device, requires_grad=True)
    fake_scores = torch.tensor([[-2.], [0.], [1.], [5.]], device=device, requires_grad=True)
    fractions = torch.tensor([[0.1], [0.75]], device=device)
    neighbor_scores = torch.tensor([[-3.], [2.], [-1.], [0.]], device=device, requires_grad=True)
    with patch.object(critic, "forward", return_value=neighbor_scores) as score_neighbors:
        with patch.object(torch, "rand_like", return_value=fractions):
            loss = stage._critic_interpolation_loss(real, fake, real_scores, fake_scores, conditioning)
        score_neighbors.assert_called_once()
        neighbors, *neighbor_conditioning = score_neighbors.call_args.args
        score_neighbors.reset_mock()
        empty_loss = stage._critic_interpolation_loss(real, fake, real_scores, real_scores, conditioning)
        score_neighbors.assert_not_called()

    selected = [0, 2]
    offsets = fractions[..., None, None] * (real[selected] - fake[selected])
    for normalized, expected in zip(neighbors.chunk(2), (fake[selected] + offsets, fake[selected] - offsets), strict=True):
        torch.testing.assert_close(normalized, generator.normalize_si_residual(expected))
        linear = torch.sinh(normalized / generator.residual_vs) / generator.residual_vh
        child = expand_parent(parent[selected]) + linear * prepared.std[selected]
        torch.testing.assert_close(F.avg_pool2d(child, 2), parent[selected])
    for value, original in zip(neighbor_conditioning, conditioning, strict=True):
        torch.testing.assert_close(value, original[selected + selected])
    torch.testing.assert_close(empty_loss, neighbor_scores.new_zeros(()))
    torch.testing.assert_close(loss, neighbor_scores.new_tensor(0.5))
    loss.backward()
    torch.testing.assert_close(neighbor_scores.grad, neighbor_scores.new_tensor([[-0.25], [0.], [0.25], [0.]]))
    assert all(value.grad is None for value in (real, fake, real_scores, fake_scores))


@pytest.mark.parametrize("weight", ["hyperplane_weight", "parent_mean_weight"])
def test_generator_loss_does_not_contaminate_critic_update(weight):
    first_g, first_c, _ = training_step(**{weight: 0.})
    second_g, second_c, _ = training_step(**{weight: 10.})
    for first, second in zip(first_c.parameters(), second_c.parameters()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert any(not torch.equal(first, second) for first, second in zip(first_g.parameters(), second_g.parameters()))


@pytest.mark.cuda
def test_training_step_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    training_step("cuda:0")


def test_checkpoint_keeps_calibrated_response_and_zoom(tmp_path):
    from terrain_higan.projects.stochastic_patch_refiner.export import load_generator

    config = PatchRefinerConfig(z_level=3, device="cpu", model_dir=tmp_path, run_name="first", checkpoint_every_steps=1)
    generator = PatchRefiner(config.z_level, residual_vs=0.5, residual_vh=2)
    critic = PatchCritic(config.patch_size)
    stage = CheckpointStage(config, generator, critic, torch.optim.Adam(generator.parameters()),
                            torch.optim.Adam(critic.parameters()), {"mean_m": 0., "std_m": 1.})
    stage.run(TrainingContext(1, StepData()))
    restored = load_generator(config.model_run_dir / "generator.pt")
    assert restored.z_level == 3
    assert restored.residual_vs.item() == 0.5
    assert restored.residual_vh.item() == 2


def test_logging_intervals_and_fixed_noise_do_not_consume_training_rng():
    generator, critic, data = training_step()
    config = PatchRefinerConfig(log_every_steps=2, image_every_steps=3)
    writer = Mock()
    logger = LogStage(config, generator, critic, writer, {"mean_m": -2000., "std_m": 2400.})
    rng = torch.get_rng_state().clone()
    logger.run(TrainingContext(1, data))
    assert not writer.mock_calls
    assert torch.equal(rng, torch.get_rng_state())
    logger.run(TrainingContext(2, data))
    assert writer.add_scalar.called and writer.add_histogram.called
    writer.add_scalar.assert_any_call("loss/generator_parent_mean", data.metrics["loss/generator_parent_mean"].item(), 2)
    writer.add_histogram.assert_any_call("residuals/block_means_before", data.residual_block_means, 2)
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


@pytest.mark.parametrize(("args", "expected_levels", "source"), [
    ([], list(range(1, 11)), "etopo"),
    (["--z-level", "4"], [4], "etopo"),
    (["--z-level", "11"], [11], "fabdem"),
    (["--source", "fabdem"], [11, 12, 13, 14], "fabdem"),
    (["--source", "main", "--z-level", "11"], [11], "main"),
])
def test_main_trains_selected_zooms(monkeypatch, args, expected_levels, source):
    from terrain_higan.projects.stochastic_patch_refiner import train

    configs = []
    monkeypatch.setattr(train, "train_patch_refiner", configs.append)
    train.main([*args, "--num-steps", "2"])

    assert [config.z_level for config in configs] == expected_levels
    assert all(config.source == source for config in configs)
    assert all(config.num_steps == 2 for config in configs)


def test_cli_enables_hyperplanes_with_critic_interpolation(monkeypatch):
    from terrain_higan.projects.stochastic_patch_refiner import train

    monkeypatch.setattr(train, "train_patch_refiner", lambda config: config)
    for source, zoom in (("etopo", 10), ("fabdem", 11), ("main", 11)):
        args = ["--z-level", str(zoom), "--source", source]
        config = train.main(args)
        assert config.critic_interpolation_loss_weight > 0
        assert config.hyperplane_loss_weight > 0
        without_interpolation = train.main([*args, "--critic-interpolation-loss-weight", "0"])
        assert without_interpolation.hyperplane_loss_weight == config.hyperplane_loss_weight
        assert train.main([*args, "--hyperplane-loss-weight", "0"]).hyperplane_loss_weight == 0
        assert train.main([*args, "--hyperplane-loss-weight", "0.5"]).hyperplane_loss_weight == 0.5


def test_fabdem_training_calibration_uses_separate_paths_and_creates_pdf(tmp_path, monkeypatch):
    from terrain_higan.etopo.sampling import PatchMeanSampler
    from terrain_higan.projects.stochastic_patch_refiner import config as refiner_config, train

    monkeypatch.setattr(refiner_config, "DEFAULT_FABDEM_BASE_DIR", tmp_path / "datasets/fabdem/v1.2")
    monkeypatch.setattr(refiner_config, "DEFAULT_FABDEM_STATS_DIR", tmp_path / "stats/fabdem")
    monkeypatch.setattr(refiner_config, "DEFAULT_MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(refiner_config, "DEFAULT_RUNS_DIR", tmp_path / "runs")
    config = PatchRefinerConfig(z_level=11)
    assert config.model_level_dir == tmp_path / "models/stochastic_patch_refiner/fabdem/z11"
    assert config.run_dir.parent == tmp_path / "runs/stochastic_patch_refiner/fabdem/z11"
    shard_dir = config.base_dir / "z11/10x10"
    shard_dir.mkdir(parents=True)
    targets = torch.randn(12, 1, 10, 10, generator=torch.Generator().manual_seed(5)) * 100
    targets.numpy().tofile(shard_dir / "shard-000000")

    calibration, pdf = train._load_training_calibration(config, "cpu")
    assert calibration.z_level == 11 and calibration.sample_count == len(targets)
    assert calibration.noise_std_m > 0
    assert calibration.asinh.si_residual is not None
    PatchMeanSampler(pdf)
    assert (tmp_path / "stats/fabdem/z11/patch_mean_pdf.pt").is_file()
    assert (tmp_path / "stats/fabdem/z11/calibration.json").is_file()
    assert not (tmp_path / "stats/z11").exists()
    with patch.object(train, "generate_patch_calibration") as regenerate:
        reused_calibration, reused_pdf = train._load_training_calibration(config, "cpu")
    regenerate.assert_not_called()
    assert reused_calibration == calibration
    torch.testing.assert_close(reused_pdf, pdf)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_requires_explicit_cuda_index(device):
    from terrain_higan.projects.stochastic_patch_refiner.train import train_patch_refiner
    with pytest.raises(ValueError, match="explicitly selected CUDA"):
        train_patch_refiner(PatchRefinerConfig(device=device))


@pytest.mark.parametrize(("z_level", "fail_export"), [(1, False), (10, False), (10, True), (11, False)])
@pytest.mark.cuda
@pytest.mark.export
def test_full_shard_training_and_publication(tmp_path, monkeypatch, z_level, fail_export):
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
        z_level=z_level, candidates_per_batch=8, patches_per_batch=4, num_steps=2,
        checkpoint_every_steps=10, image_every_steps=1, log_every_steps=1, preview_count=2,
        base_dir=tmp_path / "shards", analysis_dir=tmp_path / "stats",
        model_dir=tmp_path / "models", run_root=tmp_path / "runs", run_name="smoke",
    )
    size = config.patch_size
    shard_dir = config.base_dir / f"z{z_level}/{size}x{size}"
    shard_dir.mkdir(parents=True)
    real = torch.randn(24, 1, size, size) * 100
    real[:4] = 100
    real.numpy().tofile(shard_dir / "shard-000.bin")
    if config.source == "etopo":
        pdf_dir = config.analysis_dir / f"z{z_level}"
        pdf_dir.mkdir(parents=True)
        torch.save(torch.tensor([[-3., 3.], [1., 1.]]), pdf_dir / "patch_mean_pdf.pt")
    if fail_export:
        train.generate_patch_calibration(
            z_level, base_dir=config.base_dir, stats_dir=config.analysis_dir, device=config.device,
        )

        def unexpected_generation(*args, **kwargs):
            raise AssertionError("Training must reuse the saved calibration")

        monkeypatch.setattr(train, "generate_patch_calibration", unexpected_generation)
    previous = config.model_level_dir / "previous"
    previous.mkdir(parents=True)
    latest = config.model_level_dir / "latest"
    latest.symlink_to(previous.name, target_is_directory=True)
    original_export = train.export_generator

    def checked_export(model, directory, *, normalization):
        if directory == config.model_run_dir:
            state = torch.load(directory / "training_state.pt", weights_only=True, map_location="cpu")
            assert state["step"] == 2
            assert state["critic"] and state["generator_optimizer"]["state"]
            assert latest.resolve() == previous
            eager = load_generator(directory / "generator.pt")
            calibration = load_patch_calibration(z_level, stats_dir=config.analysis_dir)
            assert calibration.z_level == z_level and calibration.sample_count == 24
            assert eager.z_level == z_level
            assert eager.residual_vs.item() == calibration.asinh.si_residual.vs
            assert eager.residual_vh.item() == calibration.asinh.si_residual.vh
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
        assert json.loads(paths["metadata"].read_text())["training_z_levels"] == [z_level]
    events = EventAccumulator(str(config.run_dir)).Reload()
    assert events.Scalars("loss/generator_hyperplane")[-1].step == 2
    assert events.Scalars("loss/generator_hyperplane")[-1].value > 0
    assert events.Scalars("diversity/fixed_parent_rms")[-1].value > 0
    assert "images/generated_b" in events.Tags()["images"]
    assert "images/local_comparison" in events.Tags()["images"]
    assert "images/residual_comparison" in events.Tags()["images"]
    assert "residuals/generated_asinh" in events.Tags()["histograms"]
    assert "elevations/log_std" in events.Tags()["histograms"]
    histogram_tags = events.Tags()["histograms"]
    assert not any(tag.startswith(("loss/", "hyperplanes/")) for tag in histogram_tags)
    assert {"probes/0/real", "probes/0/generated"} <= set(histogram_tags)
