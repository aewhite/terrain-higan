import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.projects.z0_generator import stages as z0_stages
from terrain_higan.models.patch_critic import PatchCritic
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes
from terrain_higan.etopo.normalization import ELEVATION_MEAN_M, ELEVATION_STD_M
from terrain_higan.projects.z0_generator.stages import GANTrainStage, TensorBoardLogStage, Z0GeneratorStepData
from terrain_higan.training import TrainingContext
from terrain_higan.visualization.grids import make_logging_image_grid


class Z0GeneratorTrainingTest(unittest.TestCase):
    def test_cpu(self) -> None:
        _check_training("cpu", constant_field=False)

    def test_cpu_constant_field(self) -> None:
        _check_training("cpu", constant_field=True)

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda(self) -> None:
        _check_training("cuda", constant_field=False)

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_constant_field(self) -> None:
        _check_training("cuda", constant_field=True)

    def test_total_loss_histograms_collect_and_reset_each_interval(self) -> None:
        writer = Mock()
        stage = TensorBoardLogStage(writer=writer, patch_size=3, log_every_steps=2, image_every_steps=100)
        for step in range(1, 5):
            stage.run(TrainingContext(
                step_number=step,
                step_data=Z0GeneratorStepData(
                    generator_loss=torch.tensor(float(step), requires_grad=True),
                    discriminator_loss=torch.tensor(float(-step), requires_grad=True),
                ),
            ))
            if step == 1:
                writer.add_histogram.assert_not_called()

        calls = writer.add_histogram.call_args_list
        assert [call.args[0] for call in calls] == [
            "loss/generator_histogram", "loss/critic_histogram",
            "loss/generator_histogram", "loss/critic_histogram",
        ]
        assert [call.args[2] for call in calls] == [2, 2, 4, 4]
        for call, expected in zip(calls, ([1.0, 2.0], [-1.0, -2.0], [3.0, 4.0], [-3.0, -4.0])):
            torch.testing.assert_close(call.args[1], torch.tensor(expected))
            assert not call.args[1].requires_grad

    def test_event_file_keeps_scalar_and_histogram_tags_distinct(self) -> None:
        data = Z0GeneratorStepData(
            generator_loss=torch.tensor(1.0),
            discriminator_loss=torch.tensor(2.0),
            real_scores=torch.tensor([1.0, 2.0]),
            fake_scores=torch.tensor([-1.0, -2.0]),
            real_patches=torch.tensor([0.1, 0.2]),
            generated_norm_patches=torch.tensor([0.3, 0.4]),
            generated_norm_field=torch.tensor([0.3, 0.4]),
        )
        with TemporaryDirectory() as run_dir:
            with SummaryWriter(run_dir) as writer:
                TensorBoardLogStage(writer=writer, patch_size=3, log_every_steps=1, image_every_steps=100).run(
                    TrainingContext(step_number=1, step_data=data)
                )
            tags = EventAccumulator(run_dir).Reload().Tags()
        assert set(tags["histograms"]) == {
            "elevations/real", "elevations/generated", "scores/critic_real", "scores/critic_fake",
            "loss/generator_histogram", "loss/critic_histogram",
        }
        assert set(tags["scalars"]) == {
            "loss/generator", "loss/critic", "scores/critic_real_mean", "scores/critic_fake_mean",
        }
        assert set(tags["scalars"]).isdisjoint(tags["histograms"])

    def test_random_previews_preserve_training_rng_and_logging_intervals(self) -> None:
        writer = Mock()
        stage = TensorBoardLogStage(writer=writer, patch_size=2, log_every_steps=2, image_every_steps=3)
        field = torch.linspace(-0.5, 0.5, 70).reshape(2, 1, 5, 7)
        real_patches = torch.arange(24.).reshape(6, 1, 2, 2) / 24
        candidates = z0_stages._extract_patches(field, 2, stride=2)
        preview_rng = torch.Generator().manual_seed(0)
        expected_images = []
        rng_state = torch.get_rng_state()
        with patch(
                "terrain_higan.projects.z0_generator.stages._extract_patches",
                wraps=z0_stages._extract_patches,
        ) as extract:
            for step in range(1, 7):
                stage.run(TrainingContext(
                    step_number=step,
                    step_data=Z0GeneratorStepData(
                        real_patches=real_patches, generated_norm_field=field,
                        generator_loss=torch.tensor(float(step)),
                    ),
                ))
                assert extract.call_count == step // 3
                if step % 3 == 0:
                    for tag, images, count, scale in (
                        ("images/real_patches", real_patches, 64, 24),
                        ("images/generated_patches", candidates, 64, 24),
                        ("images/output_maps", field, 1, 4),
                    ):
                        if tag != "images/output_maps":
                            images = images[torch.randperm(len(images), generator=preview_rng)[:count]]
                        expected_images.append((tag, make_logging_image_grid(images, count, scale), step))
        assert writer.flush.call_count == 3
        assert [call.args[2] for call in writer.add_scalar.call_args_list] == [2, 4, 6]
        assert len(writer.add_image.call_args_list) == len(expected_images)
        for call, (tag, expected, step) in zip(writer.add_image.call_args_list, expected_images):
            assert call.args[0] == tag and call.args[2] == step
            torch.testing.assert_close(call.args[1], expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), rng_state)

    def test_image_logging_accepts_partial_step_data(self) -> None:
        for data, expected_tags in (
                (Z0GeneratorStepData(), []),
                (Z0GeneratorStepData(real_patches=torch.zeros(1, 1, 3, 3)), ["images/real_patches"]),
                (
                        Z0GeneratorStepData(generated_norm_field=torch.zeros(1, 1, 7, 8)),
                        ["images/generated_patches", "images/output_maps"],
                ),
        ):
            with self.subTest(expected_tags=expected_tags):
                writer = Mock()
                TensorBoardLogStage(
                    writer=writer, patch_size=3, log_every_steps=2, image_every_steps=1,
                ).run(TrainingContext(step_number=1, step_data=data))
                assert [call.args[0] for call in writer.add_image.call_args_list] == expected_tags
                writer.add_scalar.assert_not_called()
                writer.add_histogram.assert_not_called()
                writer.flush.assert_not_called()


def _check_training(device_name: str, constant_field: bool) -> None:
    device = torch.device(device_name)
    torch.manual_seed(7)
    generator = torch.nn.Conv2d(1, 1, kernel_size=1).to(device)
    if constant_field:
        with torch.no_grad():
            generator.weight.zero_()
            generator.bias.fill_(0.2)
    discriminator = PatchCritic("8/3 4/1 1/1").to(device)
    initial_generator = [parameter.detach().clone() for parameter in generator.parameters()]
    initial_discriminator = [parameter.detach().clone() for parameter in discriminator.parameters()]
    stage = GANTrainStage(
        generator=generator,
        discriminator=discriminator,
        generator_optimizer=torch.optim.SGD(generator.parameters(), lr=0.01),
        discriminator_optimizer=torch.optim.SGD(discriminator.parameters(), lr=0.01),
        noise_size=7,
        patch_size=3,
        generator_adversarial_loss_weight=1.0,
        generator_elevation_loss_weight=0.1,
        probes=make_probes(device),
        critic_center_loss_weight=0.001,
        critic_l1_loss_weight=1e-5,
        device=device,
    )
    real_patches = torch.linspace(-0.5, 0.5, 18, device=device).reshape(2, 1, 3, 3)
    context = TrainingContext(step_number=1, step_data=Z0GeneratorStepData(real_patches=real_patches))
    stage.run(context)
    data = context.step_data

    torch.testing.assert_close(data.real_patches, real_patches)
    torch.testing.assert_close(
        data.generator_loss,
        data.generator_adversarial_loss + 0.1 * data.generator_elevation_loss + data.generator_hyperplane_loss,
    )
    assert data.generated_norm_patches.shape == real_patches.shape
    assert data.real_scores.shape == data.fake_scores.shape == (2, 1)
    torch.testing.assert_close(
        data.discriminator_loss,
        data.discriminator_adversarial_loss + 0.001 * data.discriminator_output_mean_loss + 1e-5 * data.discriminator_l1_loss,
    )
    for model, initial_parameters in (
            (generator, initial_generator),
            (discriminator, initial_discriminator),
    ):
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
        assert any(
            not torch.equal(initial, parameter)
            for initial, parameter in zip(initial_parameters, model.parameters())
        )

    writer = Mock()
    TensorBoardLogStage(writer=writer, patch_size=3, log_every_steps=1, image_every_steps=1).run(context)
    logged_scalars = {call.args[0]: call.args[1] for call in writer.add_scalar.call_args_list}
    assert set(logged_scalars) == {
        "loss/generator", "loss/generator_adversarial", "loss/generator_elevation",
        "loss/critic", "loss/critic_wasserstein", "loss/critic_center", "loss/critic_l1", "loss/generator_hyperplane",
        "scores/critic_real_mean", "scores/critic_fake_mean",
    }
    assert logged_scalars["scores/critic_real_mean"] == data.real_scores.mean().item()
    assert logged_scalars["scores/critic_fake_mean"] == data.fake_scores.mean().item()
    assert logged_scalars["loss/critic"] == data.discriminator_loss.item()
    histograms = {call.args[0]: call.args[1] for call in writer.add_histogram.call_args_list}
    assert set(histograms) == {
        "elevations/real", "elevations/generated", "scores/critic_real", "scores/critic_fake",
        "loss/generator_histogram", "loss/critic_histogram",
    } | {f"probes/{index}/{population}" for index in range(9) for population in ("real", "generated")}
    probes = make_probes(device)
    for population, patches in (("real", data.real_patches), ("generated", data.generated_norm_patches)):
        expected_scores = probes(probes.normalize(patches))
        for index in range(9):
            values = histograms[f"probes/{index}/{population}"]
            torch.testing.assert_close(values, expected_scores[:, index])
            assert not values.requires_grad
    for tag, expected in (
            ("elevations/real", data.real_patches),
            ("elevations/generated", data.generated_norm_patches),
            ("scores/critic_real", data.real_scores),
            ("scores/critic_fake", data.fake_scores),
            ("loss/generator_histogram", data.generator_loss.reshape(1)),
            ("loss/critic_histogram", data.discriminator_loss.reshape(1)),
    ):
        torch.testing.assert_close(histograms[tag], expected)
    image_tags = {call.args[0] for call in writer.add_image.call_args_list}
    assert image_tags == {"images/real_patches", "images/generated_patches", "images/output_maps"}
    logged_tags = list(logged_scalars) + list(histograms) + list(image_tags)
    assert not any(
        "3x3" in tag or "2x2" in tag or "1x1" in tag or "binary" in tag or "discriminator" in tag
        for tag in logged_tags
    )


def make_probes(device="cpu"):
    return PatchHyperplanes({
        "format_version": 1, "preprocessing": "asinh_patch_deviations",
        "z_level": 0, "patch_shape": [1, 3, 3],
        "elevation_mean_m": ELEVATION_MEAN_M, "elevation_std_m": ELEVATION_STD_M,
        "patch_deviation_divisor": 0.2, "hyperplane_count": 9,
        "directions": torch.eye(9), "projection_means": torch.zeros(9), "projection_stds": torch.ones(9),
    }, z_level=0, patch_size=3).to(device)


def test_reference_generation_preserves_pdf_means_and_frozen_model():
    from terrain_higan.etopo.sampling import PatchMeanSampler
    from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
    from terrain_higan.projects.z0_generator.stages import GenerateReferencePatchesStage

    model = PatchGenerator(patch_size=3, patch_deviation_divisor=0.2)
    sampler = PatchMeanSampler(torch.tensor([[-1., 0., 1.], [1., 0., 2.]]))
    stage = GenerateReferencePatchesStage(model, sampler, 32)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    means = sampler.sample(32)
    with patch.object(sampler, "sample", return_value=means):
        context = TrainingContext(step_number=1, step_data=Z0GeneratorStepData())
        stage.run(context)
        first = context.step_data.real_patches.clone()
        stage.run(context)
    patches = context.step_data.real_patches
    torch.testing.assert_close(patches.mean((2, 3)), means, atol=1e-6, rtol=1e-5)
    assert not torch.equal(first, patches)
    assert not patches.requires_grad and not patches.is_inference()
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    # These outputs are valid inputs to trainable critic autograd.
    critic = PatchCritic("8/3 4/1 1/1")
    critic(make_probes().normalize(patches), means).sum().backward()
    assert all(p.grad is None for p in model.parameters())


def test_elevation_loss_preserves_sorted_distribution_formula():
    field = torch.tensor([0., 1., 3.], requires_grad=True)
    reference = torch.tensor([2., 0., 0.])
    errors = torch.tensor([0., 1., 1.])
    loss = GANTrainStage._compute_elevation_loss(field, reference)
    torch.testing.assert_close(loss, errors.mean() + errors.std(unbiased=False))
    loss.backward()
    assert torch.isfinite(field.grad).all() and field.grad.abs().sum() > 0


def test_hyperplane_loss_reaches_field_without_constraining_its_mean():
    from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss
    probes = make_probes()
    patches = torch.randn(4, 1, 3, 3, requires_grad=True)
    real = torch.randn_like(patches)
    loss = sorted_hyperplane_loss(probes(probes.normalize(patches)), probes(probes.normalize(real)))
    loss.backward()
    assert torch.isfinite(patches.grad).all() and patches.grad.abs().sum() > 0
    torch.testing.assert_close(probes.normalize(patches + 3), probes.normalize(patches), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("raw_value, gradient, passes_gradient", [
    (100., 1., True), (100., -1., False),
    (-100., -1., True), (-100., 1., False),
])
def test_z0_global_clip_matches_inference_and_passes_only_recovery_gradients(raw_value, gradient, passes_gradient):
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.projects.z0_generator.config import default_generator_output_clip_range
    from terrain_higan.inference.models import Z0Generator as InferenceGenerator
    model = Z0Generator()
    head = model.finalization_network[-1]
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(raw_value)
    inference = InferenceGenerator()
    inference.load_state_dict(model.state_dict())
    noise = torch.zeros(1, 1, 19, 19)
    output = model(noise)
    lower, upper = default_generator_output_clip_range()
    expected = upper if raw_value > upper else lower
    torch.testing.assert_close(output, torch.full((1, 1, 3, 3), expected))
    torch.testing.assert_close(inference(noise), output)
    (gradient * output.sum()).backward()
    expected_gradient = 9 * gradient if passes_gradient else 0.
    torch.testing.assert_close(head.bias.grad, torch.tensor([expected_gradient]))


def test_updates_isolate_critic_weights_and_spectral_norm_buffers():
    torch.manual_seed(34)
    generator = torch.nn.Conv2d(1, 1, 1)
    critic = PatchCritic("8/3 4/1 1/1")
    generator_optimizer = torch.optim.SGD(generator.parameters(), lr=0.01)
    critic_optimizer = torch.optim.SGD(critic.parameters(), lr=0.01)
    generator_before = {key: value.clone() for key, value in generator.state_dict().items()}
    critic_after_update = {}
    actual_critic_step = critic_optimizer.step

    def critic_step():
        # Critic backward must not have reached the field generator.
        assert all(parameter.grad is None for parameter in generator.parameters())
        for key, value in generator.state_dict().items():
            torch.testing.assert_close(value, generator_before[key], rtol=0, atol=0)
        actual_critic_step()
        critic_after_update.update({key: value.clone() for key, value in critic.state_dict().items()})

    with patch.object(critic_optimizer, "step", side_effect=critic_step):
        stage = GANTrainStage(
            generator=generator, discriminator=critic,
            generator_optimizer=generator_optimizer, discriminator_optimizer=critic_optimizer,
            probes=make_probes(), noise_size=7, patch_size=3,
            generator_adversarial_loss_weight=1., generator_elevation_loss_weight=0.1,
            device=torch.device("cpu"),
        )
        stage.run(TrainingContext(step_number=1, step_data=Z0GeneratorStepData(
            real_patches=torch.randn(4, 1, 3, 3),
        )))
    # The generator forward must not update critic parameters or power-iteration buffers.
    for key, value in critic.state_dict().items():
        torch.testing.assert_close(value, critic_after_update[key], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in critic.parameters())
    assert critic.training and all(parameter.requires_grad for parameter in critic.parameters())
    assert any(not torch.equal(value, generator_before[key]) for key, value in generator.state_dict().items())


def test_checkpoint_loader_checks_reference_level_and_normalization(tmp_path):
    from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
    from terrain_higan.projects.patch_generator_etopo.export import load_patch_generator, save_generator_checkpoint
    model = PatchGenerator(patch_size=3, patch_deviation_divisor=0.2)
    path = tmp_path / "generator.pt"
    save_generator_checkpoint(model, path, z_level=0)
    loaded = load_patch_generator(path, expected_z_level=0)
    assert loaded.patch_size == 3
    with pytest.raises(ValueError, match="zoom level"):
        load_patch_generator(path, expected_z_level=1)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["elevation_std_m"] *= 2
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="normalization"):
        load_patch_generator(path, expected_z_level=0)


def test_field_generator_preserves_tiled_geometry():
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.projects.z0_generator.config import GENERATOR_SHRINK
    generator = Z0Generator()
    noise = torch.randn(1, 1, 24, 25)
    with torch.no_grad():
        full = generator(noise)
        # An output subregion depends only on its input region plus the valid-conv halo.
        tiled = generator(noise[..., 2:6 + GENERATOR_SHRINK, 3:7 + GENERATOR_SHRINK])
    torch.testing.assert_close(tiled, full[..., 2:6, 3:7], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("requested, expected", [("cuda", "cuda:2"), ("cuda:1", "cuda:1")])
def test_training_resolves_cuda_device_before_selecting_it(requested, expected):
    from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
    from terrain_higan.projects.z0_generator import train

    class StopBeforeArtifacts(Exception):
        pass

    # Exercise actual trainer startup without requiring CUDA or model artifacts.
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=2) as current_device,
        patch.object(torch.cuda, "set_device", side_effect=StopBeforeArtifacts) as select_device,
        pytest.raises(StopBeforeArtifacts),
    ):
        train.train_z0_generator(input_map_config=Mock(), config=Z0GeneratorConfig(device=requested))
    select_device.assert_called_once_with(torch.device(expected))
    assert current_device.call_count == (1 if requested == "cuda" else 0)


def test_cli_exposes_reference_artifacts_and_loss_weights():
    from pathlib import Path
    from terrain_higan.projects.z0_generator import train
    with patch.object(train, "train_z0_generator") as launch:
        train.main([
            "--patch-generator-path", "models/patches/generator.pt",
            "--patch-mean-pdf-path", "data/pdf.pt", "--hyperplanes-path", "data/planes.pt",
            "--generator-hyperplane-loss-weight", "2.5", "--seed", "13",
            "--generated-images-per-batch", "8", "--patches-per-batch", "2048",
        ])
    config = launch.call_args.kwargs["config"]
    assert config.patch_generator_path == Path("models/patches/generator.pt")
    assert config.patch_mean_pdf_path == Path("data/pdf.pt")
    assert config.hyperplanes_path == Path("data/planes.pt")
    assert config.generator_hyperplane_loss_weight == 2.5 and config.seed == 13
    assert config.generated_images_per_batch == 8 and config.patches_per_batch == 2048


def test_probe_histograms_keep_columns_values_and_logging_cadence():
    real_scores = torch.tensor([[1., 10.], [2., 20.], [3., 30.]])
    generated_scores = torch.tensor([[4., 40.], [5., 50.], [6., 60.]])
    writer = Mock()
    stage = TensorBoardLogStage(writer=writer, patch_size=3, log_every_steps=2, image_every_steps=100)
    data = Z0GeneratorStepData(real_probe_scores=real_scores, generated_probe_scores=generated_scores)
    stage.run(TrainingContext(step_number=1, step_data=data))
    writer.add_histogram.assert_not_called()
    stage.run(TrainingContext(step_number=2, step_data=data))
    calls = {call.args[0]: call.args for call in writer.add_histogram.call_args_list}
    assert set(calls) == {f"probes/{index}/{population}" for index in range(2)
                          for population in ("real", "generated")}
    for population, scores in (("real", real_scores), ("generated", generated_scores)):
        for index in range(2):
            _, values, step = calls[f"probes/{index}/{population}"]
            torch.testing.assert_close(values, scores[:, index], rtol=0, atol=0)
            assert step == 2


def test_probe_histograms_are_written_to_tensorboard_events():
    data = Z0GeneratorStepData(
        real_probe_scores=torch.tensor([[1., 2.], [3., 4.]]),
        generated_probe_scores=torch.tensor([[-1., -2.], [-3., -4.]]),
    )
    with TemporaryDirectory() as run_dir:
        with SummaryWriter(run_dir) as writer:
            TensorBoardLogStage(writer=writer, patch_size=3, log_every_steps=1, image_every_steps=100).run(
                TrainingContext(step_number=1, step_data=data)
            )
        events = EventAccumulator(run_dir).Reload()
        expected = {f"probes/{index}/{population}" for index in range(2)
                    for population in ("real", "generated")}
        assert set(events.Tags()["histograms"]) == expected
        for population, scores in (("real", data.real_probe_scores), ("generated", data.generated_probe_scores)):
            for index in range(2):
                event = events.Histograms(f"probes/{index}/{population}")[0]
                assert event.step == 1
                assert event.histogram_value.num == scores.shape[0]
                assert event.histogram_value.sum == scores[:, index].sum().item()


def test_training_activations_are_leaky_and_negative_features_keep_gradients():
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
    from terrain_higan.inference.models import Z0Generator as InferenceGenerator
    for model in (Z0Generator(), InferenceGenerator(), PatchGenerator(patch_size=3, patch_deviation_divisor=0.2),
                  PatchCritic("8/3 4/1 1/1")):
        assert not any(isinstance(module, torch.nn.ReLU) for module in model.modules())
        activations = [module for module in model.modules() if isinstance(module, torch.nn.LeakyReLU)]
        assert activations
        for activation in activations:
            negative = torch.tensor([-1.], requires_grad=True)
            activation(negative).sum().backward()
            assert negative.grad.item() > 0


def test_sparse_crops_have_equal_field_counts_no_overlap_and_keep_gradients():
    # Unique values encode field, row, and column so selected locations can be recovered.
    field = torch.arange(4 * 96 * 96, dtype=torch.float32).reshape(4, 1, 96, 96).requires_grad_()
    patches = GANTrainStage._sample_field_patches(field, patch_size=3, sample_size=1024)
    assert patches.shape == (1024, 1, 3, 3)
    starts = patches[:, 0, 0, 0].detach().long()
    field_indices = starts // (96 * 96)
    torch.testing.assert_close(torch.bincount(field_indices), torch.full((4,), 256))
    positions = starts % (96 * 96)
    assert ((positions // 96) % 3 == 0).all()
    assert ((positions % 96) % 3 == 0).all()
    assert starts.unique().numel() == 1024
    patches.sum().backward()
    # Each selected pixel occurs once; there are no overlapping output crops.
    assert field.grad.max() == 1 and field.grad.sum() == 1024 * 9


@pytest.mark.parametrize("options", [
    {"patches_per_batch": 1023}, {"generated_images_per_batch": 0},
    {"patches_per_batch": 1025, "generated_images_per_batch": 4},
    {"generated_size": 12, "generated_images_per_batch": 4, "patches_per_batch": 1024},
])
def test_batch_config_rejects_insufficient_or_unbalanced_populations(options):
    from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
    with pytest.raises(ValueError):
        Z0GeneratorConfig(**options)


def test_batch_config_decouples_patch_count_from_field_area():
    from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
    for size in (96, 192):
        config = Z0GeneratorConfig(generated_size=size, generated_images_per_batch=4, patches_per_batch=1024)
        assert config.patches_per_image * config.generated_images_per_batch == config.patches_per_batch
        assert config.patches_per_batch >= 1024


def test_mean_conditioning_supplies_adversarial_gradients_to_generator_elevations():
    class MeanCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, patches, means):
            return self.scale * means

    generator = torch.nn.Conv2d(1, 1, 1)
    with torch.no_grad():
        generator.weight.zero_()
        generator.bias.zero_()
    critic = MeanCritic()
    stage = GANTrainStage(
        generator=generator, discriminator=critic,
        generator_optimizer=torch.optim.SGD(generator.parameters(), lr=0.01),
        discriminator_optimizer=torch.optim.SGD(critic.parameters(), lr=0.01),
        probes=make_probes(), noise_size=7, patch_size=3, generated_images_per_batch=2,
        generator_adversarial_loss_weight=1., generator_elevation_loss_weight=0.,
        generator_hyperplane_loss_weight=0., device=torch.device("cpu"),
    )
    context = TrainingContext(step_number=1, step_data=Z0GeneratorStepData(real_patches=torch.ones(4, 1, 3, 3)))
    stage.run(context)
    assert generator.bias.item() > 0
    assert context.step_data.generated_norm_field.shape == (2, 1, 7, 7)
    assert context.step_data.real_scores.shape == context.step_data.fake_scores.shape == (4, 1)


def test_elevation_histograms_log_equal_patch_populations_not_full_fields():
    data = Z0GeneratorStepData(
        real_patches=torch.ones(4, 1, 3, 3),
        generated_norm_patches=torch.full((4, 1, 3, 3), 2.),
        generated_norm_field=torch.full((2, 1, 7, 8), 99.),
    )
    with TemporaryDirectory() as run_dir:
        with SummaryWriter(run_dir) as writer:
            TensorBoardLogStage(writer=writer, patch_size=3, log_every_steps=1, image_every_steps=100).run(
                TrainingContext(step_number=1, step_data=data)
            )
        events = EventAccumulator(run_dir).Reload()
        real = events.Histograms("elevations/real")[0].histogram_value
        generated = events.Histograms("elevations/generated")[0].histogram_value
        assert real.num == generated.num == 36
        assert real.sum == 36 and generated.sum == 72
        assert generated.min == generated.max == 2
