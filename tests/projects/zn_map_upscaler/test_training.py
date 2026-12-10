import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner
from terrain_higan.projects.zn_map_upscaler import stages
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.generate_input_maps import MapBatchSource
from terrain_higan.projects.zn_map_upscaler.geometry import center_crop
from terrain_higan.models.patch_critic import CriticPatchFeatures, PatchCritic
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import save_zn_map_upscaler
from terrain_higan.projects.zn_map_upscaler.train import _probe_model_save
from terrain_higan.training import TrainingContext
from terrain_higan.training.patch_hyperplanes import RandomHyperplanes, sorted_hyperplane_loss
from terrain_higan.training.patch_losses import critic_loss_components

SCALAR_TAGS = [
    "loss/generator", "loss/generator_adversarial", "loss/generator_hyperplane",
    "loss/generator_parent_mean_mse", "loss/generator_parent_mean", "loss/generator_parent_mean_weighted",
    "loss/critic", "loss/critic_adversarial", "loss/critic_center", "loss/critic_l1", "loss/critic_interpolation",
    "normalization/raw_mean", "normalization/raw_std", "normalization/real_mean", "normalization/real_std",
    "residuals/block_mean_meters_mean", "residuals/block_mean_meters_rms",
    "consistency/output_parent_drift_meters_mean", "consistency/output_parent_drift_meters_rms",
]
HISTOGRAM_TAGS = [
    "residuals/denormalized", "elevations/real", "elevations/generated",
    "elevations/real_means", "elevations/generated_means", "scores/critic_real", "scores/critic_fake",
] + [f"probes/{index}/{population}" for index in range(4) for population in ("real", "generated")]
IMAGE_TAGS = [
    "images/critic_real_highest", "images/critic_real_lowest",
    "images/critic_fake_highest", "images/critic_fake_lowest",
    "images/input_maps", "images/input_metric_patches", "images/output_maps",
    "images/generated_patches", "images/input_map_cardinal_north_south",
    "images/input_map_cardinal_east_west", "images/output_map_cardinal_north_south",
    "images/output_map_cardinal_east_west", "images/real_patches",
    "images/real_patches_cardinal_north_south", "images/real_patches_cardinal_east_west",
    "images/generated_patches_cardinal_north_south", "images/generated_patches_cardinal_east_west",
]


@pytest.mark.parametrize("z_level", [1, 10, 11, 20])
def test_large_map_logs_slope_alongside_elevation(tmp_path, z_level):
    model = torch.nn.Identity()
    elevations = torch.linspace(0, 1, 32).repeat(1, 1, 32, 1)
    with (
        SummaryWriter(tmp_path) as writer,
        patch("torch.export.load", return_value=SimpleNamespace(module=lambda: model)),
        patch.object(stages, "load_zn_map_upscaler", return_value=model),
        patch.object(stages, "render_preview_tiled", return_value=elevations),
    ):
        stage = stages.ZnUpscalerLargeMapPreviewStage(
            writer, z_level=z_level, model=model, z0_pt2_path=Path("unused.pt2"),
            predecessor_model_paths=(Path("unused.safetensors"),) * (z_level - 1),
            image_every_steps=3, device=torch.device("cpu"), target_size=32,
        )
        for step in (2, 3):
            stage.run(TrainingContext(step_number=step, step_data=stages.ZnUpscalerStepData()))

    events = EventAccumulator(str(tmp_path)).Reload()
    for tag in ("images/large_scale_output_map", "images/large_scale_output_slope"):
        assert [image.step for image in events.Images(tag)] == [3]


class ZnUpscalerTrainingTest(unittest.TestCase):
    def test_invalid_materialized_maps_fail_before_coordinate_sampling(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "z0"
            source.mkdir()
            path = source / "maps_000000.npy"
            np.save(path, np.zeros((2, 1, 12, 12), dtype=np.float32))
            stage = stages.MaterializedInputMapStage(
                maps_dir=root, z_level=1, maps_per_batch=2, metric_patch_size=3,
                input_map_patch_mean_pdf=torch.tensor(((-1.0, 1.0), (1.0, 1.0))),
                selected_patch_count=1, inverse_pdf_weight_central_fraction=0.95,
                inverse_pdf_weight_cap_stddevs=5.0, device=torch.device("cpu"),
            )
            for shape, message in (((2, 2, 12, 12), "B1HW"), ((2, 1, 10, 12), "margin")):
                with self.subTest(shape=shape):
                    np.save(path, np.zeros(shape, dtype=np.float32))
                    with patch.object(stage, "_sample_metric_coordinates") as sample:
                        with self.assertRaisesRegex(ValueError, message):
                            stage.run(TrainingContext(step_number=1, step_data=stages.ZnUpscalerStepData()))
                        sample.assert_not_called()

    def test_preview_restores_live_model_mode_on_failure_without_evaluating_export(self) -> None:
        class ExportedZ0(torch.nn.Module):
            def eval(self):
                raise AssertionError("exported modules must not receive eval()")

            def forward(self, noise):
                return noise[..., 8:-8, 8:-8]

        class FailingUpscaler(torch.nn.Module):
            def forward(self, input_map, noise):
                raise RuntimeError("test inference failure")

        writer = Mock()
        model = FailingUpscaler().train()
        with patch("torch.export.load", return_value=SimpleNamespace(module=ExportedZ0)):
            stage = stages.ZnUpscalerLargeMapPreviewStage(
                writer, z_level=1, model=model, z0_pt2_path=Path("unused.pt2"),
                predecessor_model_paths=(), image_every_steps=3,
                device=torch.device("cpu"), target_size=32,
            )
        for was_training in (True, False):
            with self.subTest(was_training=was_training):
                model.train(was_training)
                with self.assertRaisesRegex(RuntimeError, "test inference failure"):
                    stage.run(TrainingContext(step_number=3, step_data=stages.ZnUpscalerStepData()))
                self.assertEqual(model.training, was_training)
        writer.add_image.assert_not_called()

    def test_center_crop_is_a_view_and_handles_odd_rectangular_maps(self) -> None:
        maps = torch.arange(7 * 9).reshape(1, 1, 7, 9)
        cropped = center_crop(maps, 4)
        torch.testing.assert_close(cropped, maps[..., 1:5, 2:6], rtol=0, atol=0)
        cropped[0, 0, 0, 0] = -1
        self.assertEqual(maps[0, 0, 1, 2].item(), -1)
        with self.assertRaisesRegex(ValueError, "Cannot crop"):
            center_crop(maps, 8)

    def test_preview_slope_shows_height_steps_at_the_correct_spacing(self) -> None:
        zoom = 13
        meters = stages.meters_per_pixel(zoom)
        step = meters / stages.load_elevation_normalization().std_m
        elevation = torch.zeros(1, 1, 4, 5, dtype=torch.float64)
        elevation[..., 2:] = step
        slope = stages._preview_slope(elevation, zoom)
        expected = torch.zeros(1, 3, 4, dtype=torch.float64)
        expected[..., 1] = 0.5
        torch.testing.assert_close(slope, expected)

    def test_materialized_source_returns_independent_writable_batches(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for index, values in enumerate(([0, 1], [2, 3, 4])):
                maps = np.array(values, dtype=np.float32)[:, None, None, None]
                np.save(path / f"maps_{index:06d}.npy", np.broadcast_to(maps, (len(values), 1, 2, 2)))
            source = MapBatchSource(path, map_size=2, start_sample=1)
            for count, expected in ((1, [1]), (5, [2, 3, 4, 0, 1]), (2, [2, 3])):
                batch = source.take(count)
                self.assertEqual(batch[:, 0, 0, 0].tolist(), expected)
                self.assertEqual(batch.dtype, np.float32)
                self.assertTrue(batch.flags.writeable)
                batch.fill(-1)
            self.assertEqual(np.load(path / "maps_000000.npy")[:, 0, 0, 0].tolist(), [0, 1])
            self.assertEqual(np.load(path / "maps_000001.npy")[:, 0, 0, 0].tolist(), [2, 3, 4])

    def test_region_sampler_preserves_coordinates_rng_and_gradients(self) -> None:
        maps = torch.arange(2 * 2 * 12 * 14, dtype=torch.float32).reshape(2, 2, 12, 14)
        maps.requires_grad_()
        rows, columns = torch.tensor([0, 6]), torch.tensor([1, 8])
        torch.manual_seed(17)
        output_rows = rows + torch.randint(3, rows.shape)
        output_columns = columns + torch.randint(3, columns.shape)
        expected_rng = torch.get_rng_state()
        expected = torch.stack([
            maps[index, :, row:row + 4, column:column + 4]
            for index, (row, column) in enumerate(zip(output_rows, output_columns))
        ])
        expected_gradient = torch.autograd.grad(expected.sum(), maps)[0]
        torch.manual_seed(17)
        with patch.object(stages, "_extract_patches", wraps=stages._extract_patches) as extract:
            patches, sampled_rows, sampled_columns = stages.sample_patches_from_regions(
                maps, rows=rows, columns=columns, region_size=6, patch_size=4,
            )
        self.assertEqual(extract.call_count, 1)
        torch.testing.assert_close(sampled_rows, output_rows)
        torch.testing.assert_close(sampled_columns, output_columns)
        torch.testing.assert_close(patches, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(patches.sum(), maps)[0], expected_gradient)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        for bad_rows, region_size, message in (
                (rows[:1], 6, "one output-space coordinate"),
                (rows, 3, "Cannot sample"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                stages.sample_patches_from_regions(
                    maps, rows=bad_rows, columns=columns, region_size=region_size, patch_size=4,
                )

    def test_cpu_training(self) -> None:
        for z_level in (1, 3, 4, 5, 11, 20):
            with self.subTest(z_level=z_level):
                _check_training(z_level, "cpu")

    def test_nonfinite_critic_gradient_stops_both_optimizers(self) -> None:
        stage, data = _check_training(1, "cpu")
        with (
            stage._critic_parameters[-1].register_hook(lambda gradient: torch.full_like(gradient, torch.nan)),
            patch.object(stage._model_optimizer, "step") as update_generator,
            patch.object(stage._critic_optimizer, "step") as update_critic,
            patch.object(stage._checkpoint, "consider") as checkpoint,
        ):
            with self.assertRaisesRegex(FloatingPointError, "Step 50001: nonfinite parameter gradients"):
                stage.run(TrainingContext(step_number=50_001, step_data=data))
        update_generator.assert_not_called()
        update_critic.assert_not_called()
        checkpoint.assert_not_called()

    @pytest.mark.cuda
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_training(self) -> None:
        for z_level in (1, 11, 20):
            with self.subTest(z_level=z_level):
                _check_training(z_level, "cuda")

    def test_logging_intervals_tags_and_event_file(self) -> None:
        _, data = _check_training(1, "cpu")
        writer = Mock()
        stage = stages.ZnUpscalerTensorBoardStage(writer, log_every_steps=2, image_every_steps=3)
        rng = torch.get_rng_state()
        for step in range(1, 7):
            stage.run(TrainingContext(step_number=step, step_data=data))
        self.assertEqual([call.args[0] for call in writer.add_scalar.call_args_list], SCALAR_TAGS * 3)
        self.assertEqual([call.args[0] for call in writer.add_histogram.call_args_list], HISTOGRAM_TAGS * 3)
        self.assertEqual([call.args[0] for call in writer.add_image.call_args_list], IMAGE_TAGS * 2)
        image_count = len(IMAGE_TAGS)
        self.assertEqual([call.args[2] for call in writer.add_image.call_args_list], [3] * image_count + [6] * image_count)
        for first, second in zip(writer.add_image.call_args_list[:image_count], writer.add_image.call_args_list[image_count:]):
            torch.testing.assert_close(first.args[1], second.args[1], rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        writer.flush.assert_not_called()
        with TemporaryDirectory() as directory:
            with SummaryWriter(directory) as real_writer:
                stages.ZnUpscalerTensorBoardStage(
                    real_writer, log_every_steps=1, image_every_steps=1,
                ).run(TrainingContext(step_number=1, step_data=data))
            tags = EventAccumulator(directory).Reload().Tags()
            self.assertEqual(set(tags["scalars"]), set(SCALAR_TAGS))
            self.assertEqual(set(tags["histograms"]), set(HISTOGRAM_TAGS))
            self.assertEqual(set(tags["images"]), set(IMAGE_TAGS))

    def test_critic_extremes_rank_patches_by_mean_spatial_score(self) -> None:
        data = stages.ZnUpscalerStepData()
        data.real_patches = torch.arange(3.0).reshape(3, 1, 1, 1)
        data.generated_patches = data.real_patches + 10
        data.real_scores = torch.tensor([[10.0, -10.0], [2.0, 2.0], [1.0, 1.0]])
        data.fake_scores = -data.real_scores
        writer = Mock()
        logger = stages.ZnUpscalerTensorBoardStage(
            writer, log_every_steps=1, image_every_steps=1,
            critic_extreme_patch_count=2,
        )
        with patch("terrain_higan.projects.zn_map_upscaler.stages.make_scored_patch_grid", return_value=torch.zeros(3, 1, 1)) as grid:
            logger._log_critic_extremes(data, 1)
        expected_indices = ([1, 2], [0, 2], [0, 2], [1, 2])
        for call, indices, patches, scores in zip(
            grid.call_args_list, expected_indices,
            (data.real_patches, data.real_patches, data.generated_patches, data.generated_patches),
            (data.real_scores, data.real_scores, data.fake_scores, data.fake_scores),
        ):
            torch.testing.assert_close(call.args[0], patches[indices])
            torch.testing.assert_close(call.args[1], scores.mean(dim=1)[indices])

    def test_cardinal_previews_use_the_same_color_scale_for_maps_and_patches(self) -> None:
        # Bilinear interpolation halves the interior steps of this ramp.
        ramp = torch.arange(4, dtype=torch.float32).repeat(1, 1, 4, 1)
        data = stages.ZnUpscalerStepData()
        data.input_map = 2 * torch.sinh(torch.tensor(0.5)) * ramp
        data.output_map = data.input_map / 2
        data.input_metric_patches = data.real_patches = data.generated_patches = data.output_map
        data.real_scores = data.fake_scores = torch.zeros(1, 1)
        data.cardinal_difference_asinh_divisor = torch.tensor(1.0)
        data.real_critic_features = data.generated_critic_features = CriticPatchFeatures(1.0)(data.real_patches)
        writer = Mock()
        stage = stages.ZnUpscalerTensorBoardStage(writer, log_every_steps=2, image_every_steps=1)
        stage.run(TrainingContext(step_number=1, step_data=data))

        previews = {call.args[0]: call.args[1] for call in writer.add_image.call_args_list}
        for name, column in (("input_map", 2), ("output_map", 0), ("real_patches", 24), ("generated_patches", 24)):
            with self.subTest(preview=name):
                colors = previews[f"images/{name}_cardinal_east_west"][1:, 0, column]
                torch.testing.assert_close(colors, torch.tensor([0.75, 0.25]))

    def test_export_failure_cleans_temporary_artifacts_without_publishing(self) -> None:
        model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
        with TemporaryDirectory() as directory:
            config = ZnUpscalerConfig(model_dir=Path(directory))
            onnx = Mock()

            def fail_save(path):
                Path(path).write_bytes(b"partial")
                raise RuntimeError("test export failure")

            onnx.save.side_effect = fail_save
            with patch("torch.export.export", return_value=Mock()), patch("torch.onnx.export", return_value=onnx), \
                    patch("torch.export.save", side_effect=lambda program, path: Path(path).write_bytes(b"pt2")):
                with self.assertRaisesRegex(RuntimeError, "test export failure"):
                    save_zn_map_upscaler(model, config)
            self.assertEqual(list(config.model_run_dir.iterdir()), [])
            self.assertFalse((config.model_dir / "z1/latest").exists())
            self.assertTrue(model.training)

    def test_startup_probe_checks_all_artifacts_and_reloads_checkpoint(self) -> None:
        config = ZnUpscalerConfig(z_level=11)
        model = Mock()

        def fake_save(model_arg, config_arg, *, output_dir, update_latest):
            self.assertIs(model_arg, model)
            self.assertIs(config_arg, config)
            self.assertFalse(update_latest)
            paths = tuple(output_dir / filename for filename in ("upscaler.safetensors", "upscaler.pt2", "upscaler.onnx"))
            for path in paths:
                path.write_bytes(b"artifact")
            return paths

        with patch("terrain_higan.projects.zn_map_upscaler.train.save_zn_map_upscaler", side_effect=fake_save), \
                patch("terrain_higan.projects.zn_map_upscaler.train.load_zn_map_upscaler") as load:
            _probe_model_save(model, config)
            load.assert_called_once()
            self.assertFalse(load.call_args.args[0].exists())

        def empty_save(*args, **kwargs):
            paths = fake_save(*args, **kwargs)
            paths[-1].write_bytes(b"")
            return paths

        with patch("terrain_higan.projects.zn_map_upscaler.train.save_zn_map_upscaler", side_effect=empty_save), \
                patch("terrain_higan.projects.zn_map_upscaler.train.load_zn_map_upscaler") as load:
            with self.assertRaisesRegex(RuntimeError, "did not write"):
                _probe_model_save(model, config)
            load.assert_not_called()


def _check_training(z_level, device_name):
    torch.manual_seed(7)
    device = torch.device(device_name)
    config = ZnUpscalerConfig(z_level=z_level,
                             generator_parent_mean_loss_weight=0.23)
    size = config.patch_size
    probes = RandomHyperplanes(count=4, patch_size=size, channels=5).to(device)
    model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION).to(device)
    critic = PatchCritic("c4/k3 c2/k1").to(device)
    initial_model = [parameter.detach().clone() for parameter in model.parameters()]
    initial_critic = [parameter.detach().clone() for parameter in critic.parameters()]
    data = stages.ZnUpscalerStepData()
    data.real_patches = torch.randn(2, 1, size, size, device=device) * 0.1
    metric_size = config.input_metric_patch_size
    data.input_map = torch.zeros(2, 1, metric_size + 8, metric_size + 8, device=device)
    data.input_metric_patches = torch.zeros(2, 1, metric_size, metric_size, device=device)
    data.output_metric_rows = torch.zeros(2, dtype=torch.long, device=device)
    data.output_metric_columns = torch.zeros(2, dtype=torch.long, device=device)
    context = TrainingContext(step_number=50_000, step_data=data)
    reference_upscaler = None
    if z_level > 10:
        data.input_map.normal_(std=0.01)
        data.input_metric_patches = data.input_map[..., 4:-4, 4:-4]
        reference_upscaler = PatchRefiner().to(device)
        stages.RefineReferencePatchesStage(reference_upscaler).run(context)
    real_before = data.real_patches.clone()
    snapshots = []

    def save_snapshot(step, score):
        snapshots.append((step, score, [parameter.detach().clone() for parameter in model.parameters()]))

    residual_geometric_mean = 0.3
    stage = stages.ZnUpscalerTrainStage(
        model=model, critic=critic, probes=probes,
        patch_features=CriticPatchFeatures(0.25).to(device),
        model_optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.0, 0.9)),
        critic_optimizer=torch.optim.AdamW(critic.parameters(), lr=1e-4, betas=(0.0, 0.9)),
        patch_size=size, patches_per_batch=2, hyperplane_loss_weight=0.7,
        parent_mean_loss_weight=config.generator_parent_mean_loss_weight,
        critic_center_loss_weight=config.critic_center_loss_weight,
        critic_l1_loss_weight=config.critic_l1_loss_weight,
        residual_geometric_mean=residual_geometric_mean,
        checkpoint=Mock(consider=save_snapshot),
    )
    full_outputs, critic_forwards = [], []
    handles = [
        model.register_forward_hook(lambda module, inputs, output: full_outputs.append(output[:, 2:].detach().clone())),
        critic.register_forward_hook(lambda module, inputs, output: critic_forwards.append(output.detach().clone())),
    ]
    with patch.object(probes, "refresh", wraps=probes.refresh) as refresh:
        stage.run(context)
    refresh.assert_called_once_with()
    for handle in handles:
        handle.remove()
    torch.testing.assert_close(data.real_patches, real_before, rtol=0, atol=0)
    expected_hyperplane = sorted_hyperplane_loss(probes(data.generated_critic_features), probes(data.real_critic_features))
    parent_error = F.avg_pool2d(full_outputs[0], 2, 2) - data.input_metric_patches
    expected_parent_mean = (parent_error / residual_geometric_mean).square().mean()
    torch.testing.assert_close(data.generator_hyperplane_loss, expected_hyperplane)
    torch.testing.assert_close(data.generator_parent_mean_mse, parent_error.square().mean())
    torch.testing.assert_close(data.generator_parent_mean_loss, expected_parent_mean)
    torch.testing.assert_close(data.generator_parent_mean_contribution,
                               config.generator_parent_mean_loss_weight * expected_parent_mean)
    (step, score, saved_params), = snapshots
    assert step == 50_000 and score == data.generator_parent_mean_mse.item()
    for saved, initial in zip(saved_params, initial_model):
        torch.testing.assert_close(saved, initial, rtol=0, atol=0)
    assert len(critic_forwards) == 1
    assert data.critic_interpolation_loss.item() == 0
    torch.testing.assert_close(data.generator_adversarial_loss, F.elu(-data.fake_scores).mean())
    torch.testing.assert_close(data.generator_loss, data.generator_adversarial_loss + 0.7 * expected_hyperplane
                               + config.generator_parent_mean_loss_weight * expected_parent_mean)
    critic_adversarial, center, l1 = critic_loss_components(data.real_scores, data.fake_scores)
    torch.testing.assert_close(data.critic_loss, critic_adversarial + center + 0.01 * l1)
    assert data.real_patches.shape == data.generated_patches.shape == (2, 1, size, size)
    for module, initial in ((model, initial_model), (critic, initial_critic)):
        assert any(not torch.equal(old, new) for old, new in zip(initial, module.parameters()))
        assert all(torch.isfinite(parameter).all() and parameter.grad is None for parameter in module.parameters())
    assert not data.output_map.requires_grad
    if reference_upscaler is not None:
        assert all(not parameter.requires_grad and parameter.grad is None for parameter in reference_upscaler.parameters())
    return stage, data
