import torch
from matplotlib.axes import Axes

from terrain_higan.projects.stochastic_patch_refiner.models import expand_parent
from terrain_higan.projects.stochastic_patch_refiner.visualization import comparison_images, comparison_values, main_comparison_images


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


def test_zero_residual_preview_uses_parent_std_and_shows_generated_detail(monkeypatch):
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
    labels = []
    set_xlabel = Axes.set_xlabel

    def record_label(axis, label, **kwargs):
        labels.append((axis.get_subplotspec().colspan.start, label))
        return set_xlabel(axis, label, **kwargs)

    monkeypatch.setattr(Axes, "set_xlabel", record_label)
    rng = torch.get_rng_state().clone()
    images = comparison_images(parent, base, generated, generated,
                               normalization={"mean_m": -2000., "std_m": 2400.},
                               critic_scores=torch.tensor([[0.5, -1., 0.25]]))
    assert torch.equal(rng, torch.get_rng_state())
    assert labels == [
        (1, "Critic +0.5"), (2, "Critic -1"), (3, "Critic +0.25"),
        (0, "Critic +0.5"), (1, "Critic -1"), (2, "Critic +0.25"),
    ]
    assert set(images) == {"local_comparison", "residual_comparison"}
    for image in images.values():
        assert image.dtype == torch.uint8 and image.shape[0] == 3
        assert image.min() < image.max()


def test_main_comparison_shares_active_teacher_ranges_and_handles_flat_parents(monkeypatch):
    parents = torch.zeros(2, 1, 5, 5)
    base = expand_parent(parents)
    residual = torch.tensor([[1., -1.], [-1., 1.]]).tile(5, 5)
    predecessor, fabdem, student = base.clone(), base.clone(), base.clone()
    predecessor[0] = 2 * residual
    fabdem[0] = 100 * residual  # Weight zero, so it should not control the scale.
    student[0] = residual
    displayed = []
    imshow = Axes.imshow

    def record_image(axis, values, **kwargs):
        displayed.append(torch.from_numpy(values))
        return imshow(axis, values, **kwargs)

    monkeypatch.setattr(Axes, "imshow", record_image)
    images = main_comparison_images(parents, predecessor, fabdem, student, student,
                                    normalization={"mean_m": 0., "std_m": 1.},
                                    fabdem_weight=torch.tensor([0., 1.]))
    assert len(displayed) == 14
    torch.testing.assert_close(displayed[2], displayed[1] * 0.5)
    torch.testing.assert_close(displayed[9], displayed[8] * 0.5)
    assert all(torch.isfinite(values).all() for values in displayed)
    assert set(images) == {"local_comparison", "residual_comparison"}
