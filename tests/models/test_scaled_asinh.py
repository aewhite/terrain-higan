"""Check independently learned input and output scales."""

import torch

from terrain_higan.models.scaled_asinh import ScaledAsinh


def test_formula_and_gradients():
    layer = ScaledAsinh(hs=-0.5, vs=0.75).double()
    x = torch.tensor([-2., 0., 0.03, 4.], dtype=torch.float64, requires_grad=True)
    expected = layer.vs.exp() * torch.asinh(layer.hs.exp() * x)
    torch.testing.assert_close(layer(x), expected)

    inputs = (x, layer.hs, layer.vs)
    assert torch.autograd.gradcheck(lambda x, hs, vs: torch.func.functional_call(
        layer, {"hs": hs, "vs": vs}, (x,),
    ), inputs)
