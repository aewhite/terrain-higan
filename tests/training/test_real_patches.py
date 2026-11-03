"""Real targets preserve dataset values and use the saved mean PDF for selection."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from terrain_higan.constants import SYNTHETIC_STD_SCALES
from terrain_higan.etopo.normalization import scale_patch_deviations
from terrain_higan.training import TrainingContext
from terrain_higan.training.real_patches import SelectRealPatchesStage


@pytest.mark.parametrize("z_level", [0, 1, 10, 11, 20])
def test_selected_reals_preserve_values_means_and_source_order(z_level):
    candidates = torch.linspace(-2., 3., 4 * 10 * 10).reshape(4, 1, 10, 10).requires_grad_()
    data = SimpleNamespace(candidate_patches=candidates)
    pdf = torch.tensor([[-2., 3.], [1., 1.]])
    stage = SelectRealPatchesStage(z_level=z_level, patch_mean_pdf=pdf, patches_per_batch=2,
                                   central_fraction=0.9, cap_stddevs=3.)
    indices = torch.tensor([3, 1])
    with patch("terrain_higan.training.real_patches.select_pdf_weighted_patches", return_value=indices) as select:
        stage.run(TrainingContext(1, data))
    expected = candidates.detach()
    if z_level > 10:
        expected = scale_patch_deviations(expected, SYNTHETIC_STD_SCALES[z_level - 11])
    torch.testing.assert_close(
        data.real_patches.flatten(2).sort().values, expected[indices].flatten(2).sort().values,
        rtol=0, atol=0,
    )
    torch.testing.assert_close(data.real_patches.mean((2, 3)), candidates.detach()[indices].mean((2, 3)))
    assert not data.real_patches.requires_grad and not data.real_patches.is_inference()
    torch.testing.assert_close(select.call_args.args[0], expected, rtol=0, atol=0)
    assert select.call_args.args[1] is pdf
    assert select.call_args.kwargs == dict(sample_count=2, central_fraction=0.9, cap_stddevs=3.)
    assert candidates.grad is None


def test_random_orientation_covers_all_rotations_and_reflections_independently():
    base = torch.arange(18, dtype=torch.float32).reshape(1, 2, 3, 3)
    offsets = (100 * torch.arange(8, dtype=torch.float32)).reshape(8, 1, 1, 1)
    patches = base.expand(8, -1, -1, -1) + offsets
    before = patches.clone()
    transforms = torch.arange(8).reshape(8, 1, 1, 1)
    data = SimpleNamespace(candidate_patches=patches)
    stage = SelectRealPatchesStage(z_level=0, patch_mean_pdf=torch.tensor([[-1., 1.], [1., 1.]]), patches_per_batch=8)
    with (
        patch("terrain_higan.training.real_patches.select_pdf_weighted_patches", return_value=torch.arange(8)),
        patch("torch.randint", return_value=transforms) as draw,
    ):
        stage.run(TrainingContext(1, data))
    augmented = data.real_patches
    draw.assert_called_once_with(8, (8, 1, 1, 1), device=patches.device)
    actual_orientations = {tuple(values.flatten().tolist()) for values in augmented - offsets}
    expected_orientations = {
        tuple(values.flatten().tolist())
        for rotation in range(4)
        for values in (torch.rot90(base[0], rotation, (-2, -1)),
                       torch.rot90(base[0], rotation, (-2, -1)).flip(-1))
    }
    assert len(actual_orientations) == len(expected_orientations) == 8
    assert actual_orientations == expected_orientations
    torch.testing.assert_close(augmented.flatten(2).sort().values, before.flatten(2).sort().values, rtol=0, atol=0)
    torch.testing.assert_close(patches, before, rtol=0, atol=0)
    assert augmented.shape == patches.shape and augmented.dtype == patches.dtype and augmented.device == patches.device


def test_pdf_sampling_favors_rare_means_without_modifying_real_pixels():
    candidates = torch.tensor([-1., 0., 1.]).reshape(3, 1, 1, 1).expand(3, 1, 3, 3)
    data = SimpleNamespace(candidate_patches=candidates)
    stage = SelectRealPatchesStage(z_level=0, patch_mean_pdf=torch.tensor([[-1., 0., 1.], [1., 4., 1.]]),
                                   patches_per_batch=2, central_fraction=1., cap_stddevs=5.)
    with patch("torch.multinomial", return_value=torch.tensor([2, 0])) as draw:
        stage.run(TrainingContext(1, data))
    torch.testing.assert_close(draw.call_args.args[0], torch.tensor([1., 0.25, 1.]))
    assert draw.call_args.kwargs == {"replacement": False}
    torch.testing.assert_close(data.real_patches, candidates[[2, 0]], rtol=0, atol=0)


def test_real_candidate_pool_must_cover_selected_count():
    stage = SelectRealPatchesStage(z_level=0, patch_mean_pdf=torch.tensor([[-1., 1.], [1., 1.]]), patches_per_batch=3)
    with pytest.raises(ValueError, match="candidate count"):
        stage.run(TrainingContext(1, SimpleNamespace(candidate_patches=torch.zeros(2, 1, 3, 3))))
