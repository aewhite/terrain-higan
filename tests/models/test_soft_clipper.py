import pytest
import torch

from terrain_higan.models.soft_clipper import SoftClipper


def test_identity_monotonic_unbounded_tails_and_gradients():
    clipper = SoftClipper(-2, 3).double()
    x = torch.tensor([-1e12, -100., -3., -2., 0., 3., 4., 100., 1e12], dtype=torch.float64, requires_grad=True)
    y = clipper(x)
    assert (y[1:] > y[:-1]).all()
    torch.testing.assert_close(y[3:6], x[3:6])
    assert (y[:3] < -2).all() and (y[6:] > 3).all()
    assert y[1] > -3 and y[-2] < 4
    y.sum().backward()
    assert (x.grad > 0).all() and torch.isfinite(x.grad).all()
    assert clipper.minimum.grad is None and clipper.maximum.grad is None
    torch.autograd.gradcheck(clipper, (x.detach().requires_grad_(),))


def test_extrema_mse_updates_only_bounds_and_orders_crossed_bounds():
    clipper = SoftClipper(3, -2)
    real = torch.tensor([-5., 0., 1., 6.], requires_grad=True)
    loss = clipper.range_loss(real)
    torch.testing.assert_close(loss, torch.tensor(9.))
    loss.backward()
    assert real.grad is None
    assert clipper.minimum.grad < 0 and clipper.maximum.grad > 0
    optimizer = torch.optim.SGD(clipper.parameters(), lr=1.)
    optimizer.step()
    torch.testing.assert_close(torch.stack(clipper.ordered_bounds()), torch.tensor([-5., 6.]))


@pytest.mark.parametrize('bound', [-2., 3.])
def test_boundary_slope_and_constant_ranges(bound):
    clipper = SoftClipper(-2., 3.).double()
    x = torch.tensor(bound, dtype=torch.float64, requires_grad=True)
    clipper(x).backward()
    torch.testing.assert_close(x.grad, torch.tensor(1., dtype=torch.float64))
    constant = SoftClipper(0, 0)
    y = constant(torch.tensor([-1., 0., 1.], requires_grad=True))
    assert y[0] < 0 < y[2] and y[1] == 0
    assert torch.isfinite(y).all()


def test_generator_range_parameters_and_mse_targets():
    from terrain_higan.projects.z0_generator.models import Z0Generator
    from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator
    from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel

    real = torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4) / 20 - 0.5
    models = [Z0Generator(), PatchGenerator(z_level=1, patch_size=4, patch_deviation_divisor=0.1),
              ZnUpscalerModel(z_level=1, layer_specs='c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1')]
    for model, count in zip(models, [2, 4, 4]):
        clippers = [module for module in model.modules() if isinstance(module, SoftClipper)]
        assert sum(len(list(module.parameters())) for module in clippers) == count
        before = model.global_clipper.minimum.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model.clip_range_loss(real).backward()
        assert all(parameter.grad is None for name, parameter in model.named_parameters() if 'clipper' not in name)
        torch.testing.assert_close(model.global_clipper.minimum.grad, before - real.min())
        optimizer.step()
        torch.testing.assert_close(model.global_clipper.minimum, before - 0.1 * (before - real.min()))
        state = model.state_dict()
        assert all(torch.isfinite(value).all() for value in state.values())
        # Old checkpoints remain loadable; new checkpoints preserve learned limits.
        model.load_state_dict({name: value for name, value in state.items() if 'clipper' not in name})
        model.load_state_dict(state)
