"""DCT heat maps and quantitative physical/shape patch comparisons."""
from unittest.mock import Mock

import numpy as np
import torch

from terrain_higan.projects.z10_patch_converter.config import PatchConverterConfig
from terrain_higan.projects.z10_patch_converter.losses import DCTMeanLoss
from terrain_higan.projects.z10_patch_converter.stages import (
    LogStage, StepData, dct_heatmap, patch_comparison_figure,
)
from terrain_higan.training.training_loop import TrainingContext


NORMALIZATION = {"mean_m": 100., "std_m": 10.}


def test_heatmap_maps_all_non_dc_cells_with_shared_magnitude_and_symmetric_error_scales():
    target = torch.linspace(-10, -1, 99)
    actual = target + torch.linspace(-2, 3, 99)
    figure = dct_heatmap(actual, target)
    panels = figure.axes[:3]
    for ax, expected in zip(panels, (target, actual, actual - target)):
        values = ax.images[0].get_array()
        assert values.shape == (10, 10)
        assert values.mask[0, 0]
        np.testing.assert_allclose(values.ravel()[1:], expected.numpy())
    assert panels[0].images[0].get_clim() == panels[1].images[0].get_clim()
    low, high = panels[2].images[0].get_clim()
    assert low == -high and high == 3
    figure.clear()


def comparison_data():
    inputs = torch.arange(200, dtype=torch.float64).reshape(2, 1, 10, 10)
    means = inputs.mean((-2, -1), keepdim=True)
    return inputs, means + 0.02 * (inputs - means)


def test_comparison_retains_physical_scales_but_reveals_preserved_structure(tmp_path):
    inputs, outputs = comparison_data()
    figure = patch_comparison_figure(inputs, outputs, NORMALIZATION)
    try:
        for row in range(2):
            axes = figure.axes[row * 6:(row + 1) * 6]
            arrays = [np.asarray(ax.images[0].get_array()) for ax in axes]
            original = inputs[row, 0].numpy()
            generated = outputs[row, 0].numpy()
            np.testing.assert_allclose(arrays[0], (original - original.mean()) * 10)
            np.testing.assert_allclose(arrays[1], (generated - generated.mean()) * 10)
            np.testing.assert_allclose(arrays[2], (generated - original) * 10)
            assert axes[0].images[0].get_clim() == axes[1].images[0].get_clim()
            assert axes[3].images[0].get_clim() == axes[4].images[0].get_clim()
            np.testing.assert_allclose(arrays[3], arrays[4], atol=1e-12)
            np.testing.assert_allclose(arrays[5], 0, atol=1e-12)
            assert axes[5].images[0].get_clim() == (-1, 1)
            assert "ratio 0.02" in axes[1].get_xlabel()
            assert "correlation 1.000" in axes[4].get_xlabel()
            assert all(ax.images[0].get_interpolation() == "nearest" for ax in axes)
        # Exercise a real renderer and keep outputs in the test's temporary directory.
        output = tmp_path / "comparison.png"
        figure.savefig(output)
        assert output.is_file()
        assert figure.get_figwidth() >= 18
    finally:
        figure.clear()


def test_flat_output_is_explicit_and_does_not_invent_normalized_structure():
    inputs, _ = comparison_data()
    outputs = inputs.mean((-2, -1), keepdim=True).expand_as(inputs)
    figure = patch_comparison_figure(inputs, outputs, NORMALIZATION)
    try:
        assert "undefined (flat)" in figure.axes[4].get_xlabel()
        assert "std 0 m; ratio 0" in figure.axes[1].get_xlabel()
        np.testing.assert_array_equal(figure.axes[4].images[0].get_array(), np.zeros((10, 10)))
        for ax in figure.axes[:12]:
            assert np.isfinite(ax.images[0].get_array()).all()
    finally:
        figure.clear()


def test_logging_combines_patch_previews_and_preserves_image_cadence():
    data = StepData()
    data.real_patches, data.generated_patches = comparison_data()
    data.actual_log_means = torch.linspace(-10, -1, 99)
    data.metrics = {"loss/dct": torch.tensor(0.5)}
    writer = Mock()
    criterion = DCTMeanLoss(data.actual_log_means, torch.full((99,), 1e-5))
    stage = LogStage(criterion, writer, PatchConverterConfig(), NORMALIZATION)
    stage.run(TrainingContext(100, data))
    writer.add_figure.assert_not_called()
    writer.reset_mock()
    stage.run(TrainingContext(1000, data))
    assert [call.args[0] for call in writer.add_scalar.call_args_list] == ["loss/dct"]
    assert [call.args[0] for call in writer.add_figure.call_args_list] == [
        "dct/log_magnitude_heatmap", "images/patch_comparison"]
    writer.add_image.assert_not_called()
    writer.add_images.assert_not_called()
    for call in writer.add_figure.call_args_list:
        call.args[1].clear()
