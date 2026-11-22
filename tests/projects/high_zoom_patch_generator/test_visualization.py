import pytest
import torch

from terrain_higan.projects.high_zoom_patch_generator.visualization import (
    normalized_patch_values, normalized_patch_image, paired_grid, comparison_values, comparison_image,
)


def test_normalized_full_patches_use_own_moments_and_keep_flats_neutral():
    ramp = torch.arange(100., dtype=torch.float64).reshape(1, 10, 10) * 1e-4 + 1
    patches = torch.stack((ramp, ramp * 3 + 7, torch.ones_like(ramp))).requires_grad_()
    values, means, stds = normalized_patch_values(patches)
    assert values.shape == (3, 1, 10, 10)
    torch.testing.assert_close(values[0], values[1])
    torch.testing.assert_close(means, patches.detach().mean((1, 2, 3)))
    torch.testing.assert_close(stds, patches.detach().std((1, 2, 3), correction=0))
    assert values[2].count_nonzero() == 0
    assert torch.isfinite(values).all() and not values.requires_grad
    expected = 2 * torch.asinh((ramp - ramp.mean()) / ramp.std(correction=0))
    torch.testing.assert_close(values[0], expected)


@pytest.mark.parametrize("signed", [False, True])
def test_labeled_comparisons_render_without_consuming_training_rng(signed):
    values = torch.linspace(-3, 3, 200).reshape(2, 1, 10, 10)
    rng = torch.get_rng_state().clone()
    image = paired_grid(values, values * 0.25, titles=("First population", "Second population"), signed=signed)
    assert image.dtype == torch.uint8 and image.shape[0] == 3
    assert image.min() < image.max()
    assert torch.equal(rng, torch.get_rng_state())


def test_full_patch_image_renders_low_relief_and_flat_rows():
    patches = torch.arange(100.).reshape(1, 1, 10, 10) * 1e-5 + 1
    patches = torch.cat((patches, torch.ones_like(patches)))
    image = normalized_patch_image(patches, normalization=dict(mean_m=-2000., std_m=2400.))
    assert image.dtype == torch.uint8 and image.shape[0] == 3
    assert image.min() < image.max()


def test_coarse_comparison_reveals_low_relief_without_hiding_amplitude():
    ramp = torch.linspace(-1, 1, 25, dtype=torch.float64).reshape(1, 1, 5, 5)
    reference = torch.cat((ramp * 1e-6 + 1, ramp * 1e-9 - 2))
    generated = (reference - reference.mean((2, 3), keepdim=True)) * 0.05 + 3
    values = comparison_values(reference, generated, center=True)
    torch.testing.assert_close(values["values"][:, 0].abs().amax((1, 2, 3)), torch.ones(2, dtype=torch.float64))
    torch.testing.assert_close(values["values"][:, 1], values["values"][:, 0] * 0.05, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(values["stds"][:, 1], values["stds"][:, 0] * 0.05, atol=1e-15, rtol=1e-5)
    assert not values["values"].requires_grad


def test_detail_comparison_preserves_signed_residual_bias_and_shows_excess():
    reference = torch.linspace(-1e-7, 1e-7, 100, dtype=torch.float64).reshape(1, 1, 10, 10)
    generated = reference * 2 + 1e-7
    values = comparison_values(reference, generated, center=False)
    torch.testing.assert_close(values["values"][:, 1], generated / 1e-7)
    assert values["values"][:, 1].max() > 1


def test_comparison_flats_are_finite_and_generated_fallback_is_shared():
    reference = torch.zeros(2, 1, 5, 5)
    generated = reference.clone()
    generated[0, 0] = torch.linspace(-1e-8, 1e-8, 25).reshape(5, 5)
    values = comparison_values(reference, generated, center=True)
    assert torch.isfinite(values["values"]).all()
    assert values["values"][0, 1].abs().max() == 1
    assert values["values"][1].count_nonzero() == 0 and values["span"][1] == 0
    assert values["reference_flat"].all()


@pytest.mark.parametrize("signed", [False, True])
def test_comparison_images_render_meter_labels_and_preserve_rng(signed):
    reference = torch.linspace(-1e-7, 1e-7, 100).reshape(1, 1, 10, 10)
    rng = torch.get_rng_state().clone()
    image = comparison_image(reference, reference * 0.05, titles=("Reference", "Generated"),
                             normalization=dict(mean_m=-2000., std_m=2400.), signed=signed)
    assert image.dtype == torch.uint8 and image.shape[0] == 3
    assert torch.equal(rng, torch.get_rng_state())
