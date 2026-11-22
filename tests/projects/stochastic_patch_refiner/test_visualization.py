import torch

from terrain_higan.projects.stochastic_patch_refiner.models import expand_parent
from terrain_higan.projects.stochastic_patch_refiner.visualization import comparison_images, comparison_values


def test_comparison_uses_shared_real_scales_and_preserves_relative_amplitude():
    parent = torch.stack((torch.full((1, 5, 5), 10.), torch.full((1, 5, 5), -100.)))
    base = expand_parent(parent)
    residual = torch.full_like(base, 2.)
    residual[..., ::2, :] = -2
    real, first, second = base + residual, base + residual * 0.25, base + residual * 2
    values = comparison_values(parent, real, first, second)
    torch.testing.assert_close(values["local"][:, 0], torch.zeros_like(base).double())
    for key, real_index, first_index, second_index in (("local", 1, 2, 3), ("residual", 0, 1, 2)):
        tensor = values[key]
        assert tensor[:, real_index].abs().max() == 1
        torch.testing.assert_close(tensor[:, first_index], tensor[:, real_index] * 0.25)
        torch.testing.assert_close(tensor[:, second_index], tensor[:, real_index] * 2)
    # Changing generated amplitudes must never change the real-derived scale.
    changed = comparison_values(parent, real, first * 10, second * 10)
    torch.testing.assert_close(changed["local_span"], values["local_span"])
    torch.testing.assert_close(changed["residual_span"], values["residual_span"])


def test_zero_residual_preview_uses_parent_std_and_shows_generated_detail():
    parent = torch.arange(25.).reshape(1, 1, 5, 5) / 10
    std = parent.std(correction=0).item()
    base = expand_parent(parent)
    generated = base.clone()
    generated[..., ::2, :] += std / 2
    generated[..., 1::2, :] -= std / 2
    values = comparison_values(parent, base, generated, generated)
    assert all(torch.isfinite(value).all() for value in values.values())
    torch.testing.assert_close(values["residual_span"], parent.double().std(correction=0).reshape(1))
    assert values["residual"][:, 0].count_nonzero() == 0
    assert values["residual"][:, 1].abs().max() > 0.49
    rng = torch.get_rng_state().clone()
    images = comparison_images(parent, base, generated, generated,
                                normalization={"mean_m": -2000., "std_m": 2400.})
    assert torch.equal(rng, torch.get_rng_state())
    assert set(images) == {"local_comparison", "residual_comparison"}
    for image in images.values():
        assert image.dtype == torch.uint8 and image.shape[0] == 3
        assert image.min() < image.max()
