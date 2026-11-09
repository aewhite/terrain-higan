import math

import pytest
import torch

from terrain_higan.models.responsive_clipper import ResponsiveClipper


def test_hard_bounds_and_responsive_gradient_directions():
    clipper = ResponsiveClipper(-2, 3).double()
    x = torch.tensor([-3., -3., -2., 0., 3., 4., 4.], dtype=torch.float64, requires_grad=True)
    upstream = torch.tensor([1., -1., 1., -2., -1., 1., -1.], dtype=torch.float64)
    output = clipper(x)
    torch.testing.assert_close(output, x.detach().clamp(-2, 3))
    output.backward(upstream)
    torch.testing.assert_close(x.grad, torch.tensor([0., -1., 1., -2., -1., 1., 0.], dtype=torch.float64))
    assert not list(clipper.parameters())
    assert set(clipper.state_dict()) == {"min_x", "max_x"}
    assert all(value.dtype == torch.float64 for value in clipper.buffers())


def test_generator_bounds_come_from_stats_and_are_not_optimized():
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
    from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel

    models = [Z0Generator(), PatchGenerator(z_level=1, patch_size=4, patch_deviation_divisor=0.2),
              ZnUpscalerModel(z_level=1, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")]
    for model in models:
        stats = model.stats
        bounds = model.global_clipper.ordered_bounds()
        torch.testing.assert_close(torch.stack(bounds), torch.tensor([stats.dataset_minimum_value, stats.dataset_maximum_value]))
        assert not any("clipper" in name for name, _ in model.named_parameters())
        if hasattr(model, "residual_clipper"):
            patch = isinstance(model, PatchGenerator)
            minimum = stats.dataset_minimum_patch_deviation if patch else stats.dataset_minimum_raw_residual
            maximum = stats.dataset_maximum_patch_deviation if patch else stats.dataset_maximum_raw_residual
            divisor = model.patch_deviation_divisor.item() if patch else stats.residual_divisor
            torch.testing.assert_close(torch.stack(model.residual_clipper.ordered_bounds()),
                                       torch.tensor([math.asinh(minimum / divisor), math.asinh(maximum / divisor)]))
        state = model.state_dict()
        model.load_state_dict(state)
        with pytest.raises(RuntimeError, match="Missing key"):
            model.load_state_dict({name: value for name, value in state.items() if "clipper" not in name})


@pytest.mark.export
def test_exported_responsive_clipper_matches_eager_forward():
    clipper = ResponsiveClipper(-2, 3)
    x = torch.tensor([-10., -2., 0., 3., 10.])
    exported = torch.export.export(clipper, (x,)).module()
    with torch.inference_mode():
        torch.testing.assert_close(exported(x), clipper(x))
