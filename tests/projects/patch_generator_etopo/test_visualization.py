"""Keep high-zoom preview detail visible without losing mean-elevation context.

Check the two independent color channels, comparable scales across zooms, and
companion coverage/layout for every TensorBoard patch-image population.
"""
from unittest.mock import Mock

import torch

from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import LogStage, PatchGeneratorStepData
from terrain_higan.projects.patch_generator_etopo.visualization import mean_delta_colors, make_mean_delta_image_grid
from terrain_higan.training.training_loop import TrainingContext
from terrain_higan.visualization import make_logging_image_grid
from terrain_higan.visualization.terrain import DEFAULT_MIN_ELEV_M, DEFAULT_MAX_ELEV_M


def test_flat_patches_show_their_mean_without_artificial_detail():
    patches = normalize_elevation(torch.zeros(2, 1, 3, 3))
    colors = mean_delta_colors(patches, torch.tensor(0.1))
    assert colors.shape == (2, 3, 3, 3)
    expected_red = -DEFAULT_MIN_ELEV_M / (DEFAULT_MAX_ELEV_M - DEFAULT_MIN_ELEV_M)
    torch.testing.assert_close(colors[:, 0], torch.full((2, 3, 3), expected_red))
    torch.testing.assert_close(colors[:, 1], torch.full((2, 3, 3), 0.5))
    assert torch.count_nonzero(colors[:, 2]) == 0


def test_small_high_zoom_variation_has_the_same_contrast_as_coarse_variation():
    deviations = torch.tensor([-2., -1., 1., 2.], dtype=torch.float64).reshape(1, 1, 2, 2)
    coarse = mean_delta_colors(0.5 + deviations * 0.1, torch.tensor(0.1, dtype=torch.float64))
    fine = mean_delta_colors(0.5 + deviations * 1e-5, torch.tensor(1e-5, dtype=torch.float64))
    torch.testing.assert_close(coarse, fine, atol=1e-10, rtol=1e-10)
    assert fine[:, 1].min() < 0.5 < fine[:, 1].max()
    # Height translation affects red, not the normalized local detail.
    shifted = mean_delta_colors(1.5 + deviations * 1e-5, torch.tensor(1e-5, dtype=torch.float64))
    assert (shifted[:, 0] > fine[:, 0]).all()
    torch.testing.assert_close(shifted[:, 1], fine[:, 1], atol=1e-10, rtol=1e-10)


def test_display_clipping_does_not_modify_input_patches_and_grid_layout_matches():
    pattern = torch.tensor([[-100., 100.], [100., -100.]]).reshape(1, 1, 2, 2)
    patches = torch.cat((pattern - 100, pattern + 100))
    before = patches.clone()
    colors = mean_delta_colors(patches, torch.tensor(1e-5))
    assert torch.isfinite(colors).all() and (colors >= 0).all() and (colors <= 1).all()
    assert colors[:, 1].min() == 0 and colors[:, 1].max() == 1
    torch.testing.assert_close(patches, before, rtol=0, atol=0)
    for count in (1, 5, 16):
        batch = torch.randn(count, 1, 3, 3)
        assert make_mean_delta_image_grid(batch, torch.tensor(0.1)).shape == make_logging_image_grid(batch).shape


def test_each_terrain_image_has_a_mean_and_delta_companion():
    config = PatchGeneratorConfig(image_every_steps=1, log_every_steps=100, checkpoint_every_steps=100,
                                  preview_elevation_count=6)
    model = PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=0.1)
    data = PatchGeneratorStepData()
    data.real_patches = torch.randn(5, 1, 3, 3)
    data.generated_patches = torch.randn(5, 1, 3, 3)
    writer = Mock()
    pdf = torch.tensor([[-3., 1.], [0.25, 0.25]])
    LogStage(config, model, writer, pdf).run(TrainingContext(1, data))
    images = {call.args[0]: call.args[1] for call in writer.add_image.call_args_list}
    populations = ("real_patches", "generated_patches", "fixed_noise_and_elevations")
    assert set(images) == {f"images/{name}{suffix}" for name in populations for suffix in ("", "_mean_and_delta")}
    for name in populations:
        normal, enhanced = images[f"images/{name}"], images[f"images/{name}_mean_and_delta"]
        assert normal.shape == enhanced.shape and enhanced.shape[0] == 3
        assert not enhanced.requires_grad
        assert torch.count_nonzero(enhanced[2]) == 0
    tile_size = config.patch_size * 4 + 4
    assert images["images/fixed_noise_and_elevations"].shape == (3, 6 * tile_size, 4 * tile_size)


def test_fixed_elevations_are_equally_spaced_inside_the_level_pdf_range():
    model = PatchGenerator(z_level=0, patch_size=3, patch_deviation_divisor=0.1)
    for count in (1, 4, 6):
        config = PatchGeneratorConfig(preview_elevation_count=count)
        for minimum, maximum in ((-3., 1.), (-1., 2.)):
            pdf = torch.tensor([[minimum, maximum], [1., 1.]])
            state = torch.get_rng_state().clone()
            stage = LogStage(config, model, Mock(), pdf)
            assert torch.equal(state, torch.get_rng_state())
            rows = stage.fixed_elevations.reshape(count, 4)
            expected = torch.linspace(minimum, maximum, count + 2)[1:-1]
            torch.testing.assert_close(rows, expected[:, None].expand(count, 4))
            assert (rows > minimum).all() and (rows < maximum).all()
            noise_rows = stage.fixed_noise.reshape(count, 4, *model.noise_shape)
            torch.testing.assert_close(noise_rows, noise_rows[:1].expand_as(noise_rows))
