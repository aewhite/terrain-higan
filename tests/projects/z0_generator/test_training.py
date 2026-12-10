from terrain_higan.dataset_stats import TERRAIN_STATS
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from terrain_higan.projects.z0_generator import stages as z0_stages
from terrain_higan.models.patch_critic import CriticPatchFeatures, PatchCritic
from terrain_higan.training.patch_hyperplanes import StandardizedHyperplanes
from terrain_higan.projects.z0_generator.stages import GANTrainStage, TensorBoardLogStage, Z0GeneratorStepData
from terrain_higan.training import TrainingContext
from terrain_higan.visualization.grids import make_logging_image_grid


class TestField(torch.nn.Conv2d):
    __test__ = False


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
            critic_interpolation_loss=torch.tensor(0.25),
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
            "loss/generator", "loss/critic", "scores/critic_real_mean", "scores/critic_fake_mean", "loss/critic_interpolation",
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


def _check_training(device_name: str, constant_field: bool, interpolation_weight: float = 1.0) -> None:
    device = torch.device(device_name)
    torch.manual_seed(7)
    generator = TestField(1, 1, kernel_size=1).to(device)
    if constant_field:
        with torch.no_grad():
            generator.weight.zero_()
            generator.bias.fill_(0.2)
    discriminator = PatchCritic("c8/k3 c4/k1 c1/k1").to(device)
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
        generator_hyperplane_loss_weight=1.0,
        probes=make_probes(device), patch_features=CriticPatchFeatures(0.25).to(device),
        critic_center_loss_weight=0.001,
        critic_l1_loss_weight=1e-5,
        critic_interpolation_loss_weight=interpolation_weight,
        device=device,
    )
    from terrain_higan.training.real_patches import SelectRealPatchesStage
    candidates = torch.linspace(-0.5, 0.5, 36, device=device).reshape(4, 1, 3, 3)
    context = TrainingContext(step_number=1, step_data=Z0GeneratorStepData(candidate_patches=candidates))
    SelectRealPatchesStage(
        patch_mean_pdf=torch.tensor([[-1., 1.], [1., 1.]], device=device), patches_per_batch=2,
    ).run(context)
    real_patches = context.step_data.real_patches.clone()
    critic_inputs = []
    handle = discriminator.register_forward_pre_hook(lambda module, inputs: critic_inputs.append(inputs[0].detach()))
    with (patch.object(stage._probes, "refresh", wraps=stage._probes.refresh) as refresh,
          patch.object(stage, "_compute_elevation_loss", wraps=stage._compute_elevation_loss) as elevation_loss):
        stage.run(context)
    refresh.assert_called_once()
    elevation_loss.assert_called_once()
    torch.testing.assert_close(elevation_loss.call_args.args[1], candidates)
    assert elevation_loss.call_args.kwargs["sample_size"] == real_patches.numel()
    handle.remove()
    data = context.step_data

    torch.testing.assert_close(data.real_patches, real_patches)
    assert len(critic_inputs) == (2 if interpolation_weight else 1)
    torch.testing.assert_close(critic_inputs[0], stage._patch_features(torch.cat((real_patches, data.generated_norm_patches))))
    torch.testing.assert_close(refresh.call_args.args[0], critic_inputs[0][:len(real_patches)])
    torch.testing.assert_close(data.generator_adversarial_loss, F.elu(-data.fake_scores).mean())
    torch.testing.assert_close(
        data.generator_loss,
        data.generator_adversarial_loss + 0.1 * data.generator_elevation_loss + data.generator_hyperplane_loss,
    )
    assert data.generated_norm_patches.shape == real_patches.shape
    assert data.real_scores.shape == data.fake_scores.shape == (2, 1)
    torch.testing.assert_close(
        data.discriminator_loss,
        data.discriminator_adversarial_loss + 0.001 * data.discriminator_output_mean_loss + 1e-5 * data.discriminator_l1_loss + interpolation_weight * data.critic_interpolation_loss,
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
        "loss/critic", "loss/critic_adversarial", "loss/critic_center", "loss/critic_l1", "loss/generator_hyperplane",
        "scores/critic_real_mean", "scores/critic_fake_mean", "loss/critic_interpolation",
    }
    assert logged_scalars["scores/critic_real_mean"] == data.real_scores.mean().item()
    assert logged_scalars["scores/critic_fake_mean"] == data.fake_scores.mean().item()
    assert logged_scalars["loss/critic"] == data.discriminator_loss.item()
    histograms = {call.args[0]: call.args[1] for call in writer.add_histogram.call_args_list}
    assert set(histograms) == {
        "elevations/real", "elevations/generated", "scores/critic_real", "scores/critic_fake",
        "loss/generator_histogram", "loss/critic_histogram",
    } | {f"probes/{index}/{population}" for index in range(9) for population in ("real", "generated")}
    probes = stage._probes
    for population, patches in (("real", data.real_patches), ("generated", data.generated_norm_patches)):
        expected_scores = probes(stage._patch_features(patches))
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
    return StandardizedHyperplanes(patch_size=3, channels=5, count=9).to(device)


def test_elevation_loss_preserves_sorted_distribution_formula():
    field = torch.tensor([0., 1., 99., 3.], requires_grad=True)
    reference = torch.tensor([2., 99., 0., 0.])
    errors = torch.tensor([0., 1., 1.])
    permutations = (torch.tensor([2, 0, 3, 1]), torch.tensor([1, 3, 0, 2]))
    with patch("torch.randperm", side_effect=permutations) as permute:
        loss = GANTrainStage._compute_elevation_loss(field, reference, sample_size=3)
    assert permute.call_count == 2
    torch.testing.assert_close(loss, errors.mean() + errors.std(unbiased=False))
    loss.backward()
    assert torch.isfinite(field.grad).all() and field.grad.abs().sum() > 0
    assert field.grad[2].item() == 0


def test_hyperplane_loss_reaches_generated_elevations():
    from terrain_higan.training.patch_hyperplanes import sorted_hyperplane_loss
    probes = make_probes()
    patch_features = CriticPatchFeatures(0.25)
    patches = torch.randn(4, 1, 3, 3, requires_grad=True)
    real = torch.randn_like(patches)
    real_features = patch_features(real)
    probes.refresh(real_features)
    loss = sorted_hyperplane_loss(probes(patch_features(patches)), probes(real_features))
    loss.backward()
    assert torch.isfinite(patches.grad).all() and patches.grad.abs().sum() > 0
    assert patches.grad.sum().abs() > 0


@pytest.mark.parametrize("raw_value, gradient", [
    (100., 1.), (100., -1.),
    (-100., -1.), (-100., 1.),
])
def test_z0_responsive_clipping_matches_inference_and_keeps_inward_gradients(raw_value, gradient):
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.inference.models import Z0Generator as InferenceGenerator
    model = Z0Generator()
    head = model.network[-1]
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(raw_value)
    inference = InferenceGenerator()
    inference.load_state_dict(model.state_dict())
    noise = torch.zeros(1, 1, 19, 19)
    output = model(noise)
    lower, upper = (value.detach() for value in model.global_clipper.ordered_bounds())
    expected = model.global_clipper(torch.tensor(raw_value)).item()
    torch.testing.assert_close(output, torch.full((1, 1, 3, 3), expected))
    torch.testing.assert_close(inference(noise), output)
    (gradient * output.sum()).backward()
    expected_gradient = 9 * gradient if raw_value * gradient > 0 else 0
    torch.testing.assert_close(head.bias.grad, head.bias.grad.new_tensor([expected_gradient]))


def test_updates_isolate_critic_weights():
    torch.manual_seed(34)
    generator = TestField(1, 1, 1)
    critic = PatchCritic("c8/k3 c4/k1 c1/k1")
    generator_optimizer = torch.optim.SGD(generator.parameters(), lr=0.01)
    critic_optimizer = torch.optim.SGD(critic.parameters(), lr=0.01)
    generator_before = {key: value.clone() for key, value in generator.state_dict().items()}
    critic_before = {key: value.clone() for key, value in critic.state_dict().items()}
    generator_step = generator_optimizer.step
    actual_critic_step = critic_optimizer.step
    forwards = []

    def update_generator():
        # Both gradients must be ready before either set of weights changes.
        for module, before in ((generator, generator_before), (critic, critic_before)):
            assert all(parameter.grad is not None for parameter in module.parameters())
            for key, value in module.state_dict().items():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        generator_step()
        for key, value in critic.state_dict().items():
            torch.testing.assert_close(value, critic_before[key], rtol=0, atol=0)

    def critic_step():
        generator_after = {key: value.clone() for key, value in generator.state_dict().items()}
        actual_critic_step()
        for key, value in generator.state_dict().items():
            torch.testing.assert_close(value, generator_after[key], rtol=0, atol=0)

    handle = critic.register_forward_hook(lambda module, inputs, output: forwards.append(
        (module.training, all(parameter.requires_grad for parameter in module.parameters()))))
    with (patch.object(generator_optimizer, "step", side_effect=update_generator),
          patch.object(critic_optimizer, "step", side_effect=critic_step)):
        stage = GANTrainStage(
            generator=generator, discriminator=critic,
            generator_optimizer=generator_optimizer, discriminator_optimizer=critic_optimizer,
            probes=make_probes(), patch_features=CriticPatchFeatures(0.25), noise_size=7, patch_size=3,
            generator_adversarial_loss_weight=1., generator_elevation_loss_weight=0.1,
            device=torch.device("cpu"),
        )
        real = torch.randn(4, 1, 3, 3)
        stage.run(TrainingContext(step_number=1, step_data=Z0GeneratorStepData(
            candidate_patches=real, real_patches=real,
        )))
    handle.remove()
    assert forwards == [(True, True)]
    assert all(parameter.grad is None for parameter in critic.parameters())
    assert critic.training and all(parameter.requires_grad for parameter in critic.parameters())
    assert any(not torch.equal(value, generator_before[key]) for key, value in generator.state_dict().items())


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
            "--base-dir", "data/dataset", "--real-candidates-per-batch", "8192",
            "--patch-mean-pdf-path", "data/pdf.pt",
            "--generator-hyperplane-loss-weight", "2.5", "--seed", "13",
            "--generated-images-per-batch", "8", "--patches-per-batch", "2048",
        ])
    config = launch.call_args.kwargs["config"]
    assert config.base_dir == Path("data/dataset") and config.real_candidates_per_batch == 8192
    assert config.patch_mean_pdf_path == Path("data/pdf.pt")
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


def test_generator_and_critic_tail_activations_keep_negative_gradients():
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.inference.models import Z0Generator as InferenceGenerator
    critic = PatchCritic("c8/k3 c4/k1 c1/k1")
    for network in (Z0Generator(), InferenceGenerator(), critic.network):
        assert not any(isinstance(module, torch.nn.ReLU) for module in network.modules())
        activations = [module for module in network.modules() if isinstance(module, torch.nn.LeakyReLU)]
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


def test_elevation_channel_supplies_adversarial_gradients_to_generator_elevations():
    class ElevationCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, features):
            return self.scale * features[:, :1].mean(dim=(2, 3))

    generator = TestField(1, 1, 1)
    with torch.no_grad():
        generator.weight.zero_()
        generator.bias.zero_()
    critic = ElevationCritic()
    stage = GANTrainStage(
        generator=generator, discriminator=critic,
        generator_optimizer=torch.optim.SGD(generator.parameters(), lr=0.01),
        discriminator_optimizer=torch.optim.SGD(critic.parameters(), lr=0.01),
        probes=make_probes(), patch_features=CriticPatchFeatures(0.25), noise_size=7, patch_size=3, generated_images_per_batch=2,
        generator_adversarial_loss_weight=1., generator_elevation_loss_weight=0.,
        generator_hyperplane_loss_weight=0., device=torch.device("cpu"),
    )
    real = torch.ones(4, 1, 3, 3)
    context = TrainingContext(step_number=1, step_data=Z0GeneratorStepData(candidate_patches=real, real_patches=real))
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


def test_nearest_real_interpolation_encodes_neighbors_and_isolates_gradients():
    stage = object.__new__(GANTrainStage)
    stage._patch_features = CriticPatchFeatures(0.25)
    critic = torch.nn.Linear(1, 1, bias=False)
    critic.weight.data.fill_(-1.)
    captured = []

    def score(features):
        captured.append(features)
        return critic(features[:, :1].mean(dim=(2, 3)))

    stage._discriminator = score
    fake = torch.tensor([0., 0.2]).reshape(2, 1, 1, 1).requires_grad_()
    real = torch.tensor([1., 5.]).reshape(2, 1, 1, 1)
    baseline = torch.zeros(2, 1, requires_grad=True)
    with patch("torch.rand_like", side_effect=lambda values: torch.full_like(values, 0.5)):
        loss = stage._nearest_real_interpolation_loss(fake, real, baseline, torch.ones(2, 1))
    neighbors = torch.tensor([0.5, 0.6, -0.5, -0.2]).reshape(4, 1, 1, 1)
    torch.testing.assert_close(captured[0], stage._patch_features(neighbors))
    torch.testing.assert_close(loss, torch.tensor(0.45))
    loss.backward()
    assert critic.weight.grad is not None
    assert fake.grad is None and baseline.grad is None

    zero = stage._nearest_real_interpolation_loss(fake, real, baseline, torch.zeros(2, 1))
    assert zero.item() == 0


def test_zero_interpolation_weight_skips_neighbor_forward():
    _check_training("cpu", False, interpolation_weight=0.0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_generator_training_smoke():
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.projects.z0_generator.config import CRITIC_LAYER_SPECS

    device = torch.device("cuda:0")
    generator = Z0Generator().to(device)
    critic = PatchCritic(CRITIC_LAYER_SPECS).to(device)
    stage = GANTrainStage(
        generator=generator, discriminator=critic,
        generator_optimizer=torch.optim.AdamW(generator.parameters(), lr=1e-4),
        discriminator_optimizer=torch.optim.AdamW(critic.parameters(), lr=1e-4),
        probes=make_probes(device), patch_features=CriticPatchFeatures(0.25).to(device), noise_size=28, patch_size=3,
        generator_adversarial_loss_weight=1., generator_elevation_loss_weight=1.,
        device=device,
    )
    for step in range(3):
        real = torch.randn(4, 1, 3, 3, device=device)
        data = Z0GeneratorStepData(candidate_patches=real, real_patches=real)
        stage.run(TrainingContext(step_number=step, step_data=data))
        for loss in (data.generator_loss, data.discriminator_loss, data.critic_interpolation_loss):
            assert torch.isfinite(loss)
    assert all(torch.isfinite(value).all() for value in generator.parameters())
