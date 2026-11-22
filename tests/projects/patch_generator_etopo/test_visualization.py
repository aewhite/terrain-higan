"""Check standardized patch detail, physical annotations, and TensorBoard coverage."""
from unittest.mock import Mock

import numpy as np
import torch

from terrain_higan.etopo.normalization import normalize_elevation
from terrain_higan.projects.patch_generator_etopo.config import PatchGeneratorConfig
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
from terrain_higan.projects.patch_generator_etopo.stages import LogStage, PatchGeneratorStepData
from terrain_higan.projects.patch_generator_etopo.visualization import make_normalized_patch_figure
from terrain_higan.training.training_loop import TrainingContext


def test_flat_patches_have_zero_detail_and_keep_their_mean_annotation():
    patches = normalize_elevation(torch.full((2, 1, 3, 3), 1234.))
    figure = make_normalized_patch_figure(patches)
    for axis in figure.axes[:2]:
        values = np.asarray(axis.images[0].get_array())
        assert np.isfinite(values).all() and np.count_nonzero(values) == 0
        assert 'mean = 1234.0 m' in axis.get_title()
        assert 'std = 0 m' in axis.get_title()


def test_contrast_is_independent_of_patch_offset_and_spread():
    pattern = torch.tensor([-2., -1., 1., 2.], dtype=torch.float64).reshape(1, 1, 2, 2)
    patches = torch.cat((.5 + pattern * .1, 1.5 + pattern * 1e-5))
    before = patches.clone()
    figure = make_normalized_patch_figure(patches)
    images = [axis.images[0] for axis in figure.axes[:2]]
    displayed = [torch.from_numpy(np.asarray(image.get_array())) for image in images]
    torch.testing.assert_close(displayed[0], displayed[1], rtol=1e-10, atol=1e-10)
    for values in displayed:
        torch.testing.assert_close(values.mean(), torch.tensor(0., dtype=values.dtype), atol=1e-10, rtol=0)
        torch.testing.assert_close(values.std(correction=0), torch.tensor(1., dtype=values.dtype))
    assert images[0].get_clim() == images[1].get_clim()
    assert images[0].get_clim()[0] == -images[0].get_clim()[1]
    torch.testing.assert_close(patches, before, rtol=0, atol=0)


def test_annotations_use_original_mean_and_population_std_in_meters():
    patches = normalize_elevation(torch.tensor([1134., 1334., 1134., 1334.]).reshape(1, 1, 2, 2))
    figure = make_normalized_patch_figure(patches)
    title = figure.axes[0].get_title()
    assert 'mean = 1234.0 m' in title
    assert 'std = 100 m' in title


def test_all_patch_populations_log_annotated_figures():
    config = PatchGeneratorConfig(image_every_steps=1, log_every_steps=100, checkpoint_every_steps=100,
                                  preview_elevation_count=6)
    model = make_generator(z_level=0, patch_size=3)
    data = PatchGeneratorStepData()
    data.real_patches = torch.randn(5, 1, 3, 3)
    data.generated_patches = torch.randn(5, 1, 3, 3)
    writer = Mock()
    LogStage(config, model, writer, (-3., 1.)).run(TrainingContext(1, data))
    figures = {call.args[0]: call.args[1] for call in writer.add_figure.call_args_list}
    assert set(figures) == {'images/real_patches', 'images/generated_patches', 'images/fixed_noise_and_elevations'}
    for name, count in (('real_patches', 5), ('generated_patches', 5), ('fixed_noise_and_elevations', 24)):
        axes = [axis for axis in figures[f'images/{name}'].axes if axis.images]
        assert len(axes) == count
        assert all('mean =' in axis.get_title() and 'std =' in axis.get_title() for axis in axes)
    fixed_axes = [axis for axis in figures['images/fixed_noise_and_elevations'].axes if axis.images]
    assert all(axis.get_subplotspec().get_gridspec().ncols == 4 for axis in fixed_axes)
    assert all(call.args[2] == 1 and call.kwargs['close'] for call in writer.add_figure.call_args_list)


def test_fixed_elevations_are_equally_spaced_inside_the_preview_range():
    model = make_generator(z_level=0, patch_size=3)
    for count in (1, 4, 6):
        config = PatchGeneratorConfig(preview_elevation_count=count)
        for minimum, maximum in ((-3., 1.), (-1., 2.)):
            state = torch.get_rng_state().clone()
            stage = LogStage(config, model, Mock(), (minimum, maximum))
            assert torch.equal(state, torch.get_rng_state())
            rows = stage.fixed_elevations.reshape(count, 4)
            expected = torch.linspace(minimum, maximum, count + 2)[1:-1]
            torch.testing.assert_close(rows, expected[:, None].expand(count, 4))
            assert (rows > minimum).all() and (rows < maximum).all()
            noise_rows = stage.fixed_noise.reshape(count, 4, *model.noise_shape)
            torch.testing.assert_close(noise_rows, noise_rows[:1].expand_as(noise_rows))


def make_generator(**kwargs):
    config = PatchGeneratorConfig(z_level=kwargs["z_level"])
    return PatchGenerator(**{
        "encoder_layer_specs": config.encoder_layer_specs,
        "generator_layer_specs": config.generator_layer_specs,
        **kwargs,
    })
