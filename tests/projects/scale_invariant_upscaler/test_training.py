from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.projects.scale_invariant_upscaler.config import ScaleInvariantUpscalerConfig
from terrain_higan.projects.scale_invariant_upscaler.models import ScaleInvariantUpscaler, PatchCritic, PatchHyperplanes
from terrain_higan.projects.scale_invariant_upscaler.stages import StepData, SelectPatchesStage, TrainStage
from terrain_higan.training.training_loop import TrainingContext


def small_config():
    return ScaleInvariantUpscalerConfig(z_levels=(8, 9, 10), patches_per_batch=12, candidates_per_level=32)


@pytest.mark.parametrize("z_levels", [(10,), (9, 7), (8, 9, 10)])
def test_equal_level_sampling_and_real_pooling(monkeypatch, z_levels):
    config = replace(small_config(), z_levels=z_levels)
    data = StepData()
    seen = []
    for z in z_levels:
        patches = torch.full((32, 1, 10, 10), float(z))
        patches[..., ::2, :] += 0.25
        patches[..., 1::2, :] -= 0.25
        setattr(data, f"candidate_z{z}", patches)
    pdfs = {z: torch.tensor([[0., 20.], [1., 1.]]) for z in z_levels}

    def select(candidates, pdf, **kwargs):
        seen.append((candidates, pdf, kwargs))
        return torch.arange(kwargs["sample_count"])

    monkeypatch.setattr("terrain_higan.projects.scale_invariant_upscaler.stages.select_pdf_weighted_patches", select)
    SelectPatchesStage(config, pdfs).run(TrainingContext(1, data))
    assert len(seen) == len(z_levels)
    for z, (candidates, pdf, kwargs) in zip(z_levels, seen):
        torch.testing.assert_close(candidates, getattr(data, f"candidate_z{z}"))
        assert pdf is pdfs[z]
        assert kwargs["sample_count"] == config.patches_per_batch // len(z_levels)
        assert (data.real_patches.mean((1, 2, 3)) == z).sum() == config.patches_per_batch // len(z_levels)
    torch.testing.assert_close(data.inputs, F.avg_pool2d(data.real_patches, 2))


def test_mean_balancing_downweights_dense_region():
    torch.manual_seed(42)
    config = replace(small_config(), candidates_per_level=1000, patches_per_batch=600)
    # Each level has a 9:1 abundance ratio, matched by its PDF densities.
    candidates = torch.cat((torch.zeros(900), torch.ones(100)))[:, None, None, None].expand(-1, 1, 10, 10)
    candidates = candidates.clone()
    candidates[..., ::2, :] += 0.01
    candidates[..., 1::2, :] -= 0.01
    pdf = torch.tensor([[0., 1.], [0.9, 0.1]])
    data = StepData()
    for z in (8, 9, 10):
        setattr(data, f"candidate_z{z}", candidates)
    SelectPatchesStage(config, {z: pdf for z in (8, 9, 10)}).run(TrainingContext(1, data))
    # Balanced selection substantially increases the rare group's original 10% share.
    assert data.real_patches.mean().item() > 0.25


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_adversarial_training_step(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(3)
    generator, critic, probes = ScaleInvariantUpscaler().to(device), PatchCritic().to(device), PatchHyperplanes().to(device)
    gopt, copt = torch.optim.Adam(generator.parameters()), torch.optim.Adam(critic.parameters())
    real = torch.randn(12, 1, 10, 10, device=device)
    real[:3] = 0  # The model/losses still support flat inputs independently of selection.
    data = StepData()
    data.real_patches, data.inputs = real, F.avg_pool2d(real, 2)
    before = generator.decoder_tail[-1].weight.detach().clone()
    stage = TrainStage(generator, critic, probes, gopt, copt, small_config())
    forwards = []
    critic_inputs = []

    def capture(module, inputs, output):
        forwards.append((module.training, all(parameter.requires_grad for parameter in module.parameters())))
        critic_inputs.append(tuple(value.detach().clone() for value in inputs))

    handle = critic.register_forward_hook(capture)
    stage.run(TrainingContext(1, data))
    handle.remove()
    assert forwards == [(True, True)]
    from terrain_higan.projects.scale_invariant_upscaler.models import normalize_patches
    real_norm, real_mean, real_std = normalize_patches(real)
    fake_norm, fake_mean, fake_std = normalize_patches(data.generated_patches)
    labels = data.pair_labels.bool().reshape(-1, 1, 1, 1)
    expected_pairs = torch.cat((torch.where(labels, real_norm, fake_norm),
                                torch.where(labels, fake_norm, real_norm)), dim=1)
    expected_means = torch.cat((torch.where(labels, real_mean, fake_mean),
                                torch.where(labels, fake_mean, real_mean)), dim=1).flatten(1)
    expected_stds = torch.cat((torch.where(labels, real_std, fake_std),
                               torch.where(labels, fake_std, real_std)), dim=1).flatten(1)
    for actual, expected in zip(critic_inputs[0], (expected_pairs, expected_means, expected_stds)):
        torch.testing.assert_close(actual, expected)
    from terrain_higan.projects.scale_invariant_upscaler.losses import paired_adversarial_losses
    expected_critic, expected_generator = paired_adversarial_losses(data.pair_scores, data.pair_labels)
    torch.testing.assert_close(data.metrics["loss/critic_adversarial"], expected_critic)
    torch.testing.assert_close(data.generator_adversarial_loss, expected_generator)
    torch.testing.assert_close(data.normalized_residuals.mean((2, 3)), torch.zeros(len(real), 1, device=device), atol=1e-7, rtol=0)
    torch.testing.assert_close(data.generated_patches.mean((2, 3)), data.inputs.mean((2, 3)))
    config = small_config()
    torch.testing.assert_close(data.metrics["loss/generator"],
        data.generator_adversarial_loss + config.hyperplane_loss_weight * data.hyperplane_loss
        + config.parent_mean_loss_weight * data.metrics["loss/generator_parent_mean"])
    assert all(torch.isfinite(metric) for metric in data.metrics.values())
    assert not torch.equal(before, generator.decoder_tail[-1].weight)
    assert all(p.requires_grad for p in critic.parameters())
    assert data.generated_patches.shape == real.shape
    # Logged probes are the exact, detached projections used by this step's loss.
    from terrain_higan.projects.scale_invariant_upscaler.models import normalize_patches
    from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss

    assert not data.real_probe_scores.requires_grad
    assert not data.generated_probe_scores.requires_grad
    torch.testing.assert_close(data.real_probe_scores, probes(normalize_patches(real)[0]))
    torch.testing.assert_close(data.generated_probe_scores, probes(normalize_patches(data.generated_patches)[0]))
    torch.testing.assert_close(data.hyperplane_loss,
                               sorted_hyperplane_loss(data.generated_probe_scores, data.real_probe_scores))
    for tag, values in data.loss_histograms.items():
        assert not values.requires_grad
        torch.testing.assert_close(values.mean(), data.metrics[tag])
    for scores in (data.pair_scores, data.pair_labels):
        assert not scores.requires_grad
        assert scores.shape[0] == len(real)


@pytest.mark.parametrize("kwargs", [{"patches_per_batch": 7, "z_levels": (8, 9)}, {"candidates_per_level": 1},
                                    {"parent_mean_loss_weight": -1},
                                    {"minimum_steps": 600000}, {"z_levels": ()}, {"z_levels": (10, 10)},
                                    {"z_levels": (6,)}, {"z_levels": (11,)}])
def test_config_invariants(kwargs):
    with pytest.raises(ValueError):
        ScaleInvariantUpscalerConfig(**kwargs)


def test_cli_passes_sampling_and_preservation_controls(monkeypatch):
    from terrain_higan.projects.scale_invariant_upscaler import train

    received = []
    monkeypatch.setattr(train, "train_scale_invariant_upscaler", received.append)
    train.main([])
    assert received.pop().z_levels == (10,)
    train.main(["--patches-per-batch", "7", "--parent-mean-loss-weight", "0.2", "--device", "cuda:0"])
    assert received[0].patches_per_batch == 7
    assert received[0].z_levels == (10,)
    assert received[0].parent_mean_loss_weight == 0.2
    train.main(["--z-levels", "9", "7", "--patches-per-batch", "14"])
    assert received[-1].z_levels == (9, 7)
    assert received[-1].patches_per_batch == 14


@pytest.mark.cuda
@pytest.mark.export
@pytest.mark.parametrize("export_failure", [False, True])
@pytest.mark.parametrize("z_levels", [(10,), (9, 7)])
def test_training_entry_point_artifacts_and_tensorboard(tmp_path, monkeypatch, export_failure, z_levels):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import json
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from terrain_higan.projects.scale_invariant_upscaler import train
    from terrain_higan.projects.scale_invariant_upscaler.export import load_generator

    config = ScaleInvariantUpscalerConfig(
        device="cuda:0", z_levels=z_levels, patches_per_batch=12, candidates_per_level=32,
        num_steps=2, minimum_steps=0, loss_lookback_steps=1,
        log_every_steps=1, image_every_steps=1, checkpoint_every_steps=10 if export_failure else 1, preview_count=3,
        base_dir=tmp_path / "shards", analysis_dir=tmp_path / "pdfs",
        model_dir=tmp_path / "models", run_root=tmp_path / "runs", run_name="smoke",
    )
    for z in config.z_levels:
        shard_dir = config.base_dir / f"z{z}" / "10x10"
        shard_dir.mkdir(parents=True)
        patches = torch.randn(64, 1, 10, 10) * 500
        patches[:8] = 0  # Exercise flat filtering through the actual shard loader.
        patches.numpy().tofile(shard_dir / "shard-00000.bin")
        pdf_dir = config.analysis_dir / f"z{z}"
        pdf_dir.mkdir(parents=True)
        torch.save(torch.tensor([[-3., 3.], [1., 1.]]), pdf_dir / "patch_mean_pdf.pt")
    previous_run = config.model_dir / "previous"
    previous_run.mkdir(parents=True)
    latest = config.model_dir / "latest"
    latest.symlink_to(previous_run.name, target_is_directory=True)
    actual_export = train.export_generator
    final_exports = []

    def checked_export(generator, output_dir, *, normalization, training_z_levels):
        assert training_z_levels == config.z_levels
        if output_dir == config.model_run_dir:
            # Final weights and optimizer state must already be durable, even
            # when training ended between periodic checkpoint intervals.
            checkpoint = torch.load(output_dir / "generator.pt", weights_only=True)
            assert checkpoint["training_z_levels"] == config.z_levels
            for key, value in generator.state_dict().items():
                torch.testing.assert_close(checkpoint["state_dict"][key], value.cpu())
            state = torch.load(output_dir / "training_state.pt", weights_only=True, map_location="cpu")
            assert state["steps"] == 2
            for optimizer in ("generator_optimizer", "critic_optimizer"):
                assert state[optimizer]["state"]
                assert all(value["step"].item() == 2 for value in state[optimizer]["state"].values())
            assert state["critic"]
            assert state["critic_type"] == "paired_patch"
            assert latest.resolve() == previous_run
            final_exports.append(output_dir)
            if export_failure:
                raise AssertionError("simulated export parity failure")
        return actual_export(generator, output_dir, normalization=normalization, training_z_levels=training_z_levels)

    monkeypatch.setattr(train, "export_generator", checked_export)
    if export_failure:
        with pytest.raises(AssertionError, match="simulated export parity failure"):
            train.train_scale_invariant_upscaler(config)
        assert final_exports == [config.model_run_dir]
        assert latest.resolve() == previous_run
        assert not (config.model_run_dir / "generator.onnx").exists()
        assert not (config.model_run_dir / "generator.pt2").exists()
        loaded = load_generator(config.model_run_dir / "generator.pt")
        assert loaded(torch.randn(1, 1, 5, 5), torch.randn(1, 1, 15, 15)).shape == (1, 1, 10, 10)
        events = EventAccumulator(str(config.run_dir)).Reload()
        assert events.Scalars("loss/generator")[-1].step == 2
        return
    paths = train.train_scale_invariant_upscaler(config)
    assert final_exports == [config.model_run_dir]
    assert all(path.exists() for path in paths.values())
    assert (config.model_dir / "latest").resolve() == config.model_run_dir
    assert (config.model_run_dir / "training_state.pt").exists()
    assert (config.model_run_dir / "patch_mean_pdfs.pt").exists()
    assert set(torch.load(config.model_run_dir / "patch_mean_pdfs.pt", weights_only=True)) == set(config.z_levels)
    assert json.loads((config.model_run_dir / "training_config.json").read_text())["z_levels"] == list(config.z_levels)
    assert json.loads(paths["metadata"].read_text())["elevation_normalization"]["std_m"] > 0
    assert json.loads(paths["metadata"].read_text())["training_z_levels"] == list(config.z_levels)
    loaded = load_generator(paths["checkpoint"])
    assert loaded(torch.randn(1, 1, 5, 5), torch.randn(1, 1, 15, 15)).shape == (1, 1, 10, 10)
    events = EventAccumulator(str(config.run_dir)).Reload()
    assert "loss/generator_parent_mean" in events.Tags()["scalars"]
    assert "loss/generator_hyperplane" in events.Tags()["scalars"]
    assert "images/generated_patches" in events.Tags()["images"]
    assert "images/real_patches" in events.Tags()["images"]
    assert "normalized/real" in events.Tags()["images"]
    for z in config.z_levels:
        assert events.Scalars(f"sampling/z{z}_count")[-1].value == config.patches_per_batch // len(config.z_levels)
    for z in set((7, 8, 9, 10)) - set(config.z_levels):
        assert f"sampling/z{z}_count" not in events.Tags()["scalars"]
    for tag in ("scores/critic_pair", "scores/critic_pair_margin",
                "loss/critic_adversarial", "loss/critic_center", "loss/critic_l1",
                "loss/generator_adversarial", "loss/generator_hyperplane", "loss/generator_parent_mean",
                "loss/generator_parent_mean_weighted", "elevations/real", "elevations/generated",
                "elevations/real_means", "elevations/generated_means",
                "residuals/normalized", "residuals/means", "residuals/stds", "residuals/sums"):
        assert tag in events.Tags()["histograms"]
        assert events.Histograms(tag)[-1].step == 2
    for tag in ("elevations/mean_delta", "elevations/std_scale", "loss/generator_residual_moments"):
        assert tag not in events.Tags()["histograms"]
    assert "scores/generator_fake" not in events.Tags()["histograms"]
    assert "scores/critic_real" not in events.Tags()["histograms"]
    assert "scores/critic_fake" not in events.Tags()["histograms"]
    accuracy = events.Scalars("scores/critic_pair_accuracy")[-1].value
    assert 0 <= accuracy <= 1
    assert "loss/hyperplane" not in events.Tags()["scalars"]
    assert "loss/parent_mean" not in events.Tags()["scalars"]
    for index in range(16):
        for population in ("real", "generated"):
            tag = f"probes/{index}/{population}"
            assert tag in events.Tags()["histograms"]
            histogram = events.Histograms(tag)[-1]
            assert histogram.step == 2
            assert histogram.histogram_value.num == config.patches_per_batch


def test_logging_obeys_scalar_and_image_intervals(tmp_path):
    from unittest.mock import Mock
    from terrain_higan.projects.scale_invariant_upscaler.stages import LogStage

    config = replace(small_config(), log_every_steps=2, image_every_steps=3,
                     checkpoint_every_steps=10, model_dir=tmp_path)
    data = StepData()
    data.real_patches = torch.randn(12, 1, 10, 10)
    data.generated_patches = torch.randn_like(data.real_patches)
    data.normalized_residuals = torch.randn_like(data.real_patches)
    data.inputs = F.avg_pool2d(data.real_patches, 2)
    data.pair_scores = torch.randn(12, 1)
    data.pair_labels = torch.randint(2, (12, 1)).float()
    data.real_probe_scores = torch.randn(12, 16)
    data.generated_probe_scores = torch.randn(12, 16)
    data.metrics = {"loss/generator_hyperplane": torch.tensor(1.)}
    writer = Mock()
    logger = LogStage(config, ScaleInvariantUpscaler(), writer, normalization=None)
    logger.run(TrainingContext(1, data))
    assert not writer.mock_calls
    logger.run(TrainingContext(2, data))
    writer.add_scalar.assert_any_call("loss/generator_hyperplane", 1., 2)
    assert writer.add_histogram.called
    assert not writer.add_image.called
    writer.reset_mock()
    logger.run(TrainingContext(3, data))
    assert writer.add_image.called
    assert not writer.add_scalar.called
    assert not writer.add_histogram.called


def test_flat_real_patches_are_removed_before_pdf_selection(monkeypatch):
    config = replace(small_config(), patches_per_batch=6)
    data = StepData()
    seen = []
    for z in (8, 9, 10):
        # Both zero and nonzero constant patches are rejected. Tiny variation
        # and detail that disappears under average pooling must be retained.
        patches = torch.zeros(4, 1, 10, 10)
        patches[1] = 0.1
        patches[2, ..., 0, 0] = 1e-14
        patches[3, ..., ::2, :] = 1
        patches[3, ..., 1::2, :] = -1
        setattr(data, f"candidate_z{z}", patches)

    def select(candidates, pdf, **kwargs):
        seen.append(candidates)
        return torch.arange(kwargs["sample_count"])

    monkeypatch.setattr("terrain_higan.projects.scale_invariant_upscaler.stages.select_pdf_weighted_patches", select)
    SelectPatchesStage(config, {z: None for z in (8, 9, 10)}).run(TrainingContext(1, data))
    assert len(seen) == 3
    for z, candidates in zip((8, 9, 10), seen):
        torch.testing.assert_close(candidates, getattr(data, f"candidate_z{z}")[2:])
    assert data.real_patches.shape == (6, 1, 10, 10)
    assert (data.real_patches.amax((1, 2, 3)) != data.real_patches.amin((1, 2, 3))).all()
    torch.testing.assert_close(data.inputs, F.avg_pool2d(data.real_patches, 2))


@pytest.mark.parametrize("nonflat_count", [0, 3])
def test_insufficient_nonflat_candidates_explains_batch_requirement(nonflat_count):
    config = small_config()
    data = StepData()
    data.candidate_z8 = torch.zeros(32, 1, 10, 10)
    data.candidate_z8[:nonflat_count, ..., 0, 0] = 1
    with pytest.raises(ValueError, match=f"z8 has only {nonflat_count} nonflat candidate patches; need 4"):
        SelectPatchesStage(config, {}).run(TrainingContext(1, data))
