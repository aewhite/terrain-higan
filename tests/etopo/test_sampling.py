"""Distribution sampling honors the bin masses exported by patch analysis."""
import pytest
import torch

from terrain_higan.etopo.sampling import PatchMeanSampler


def test_pdf_bin_mass_support_and_continuous_samples():
    torch.manual_seed(27)
    sampler = PatchMeanSampler(torch.tensor([[0., 1., 2.], [1., 0., 3.]]))
    values = sampler.sample(20_000).flatten()
    assert values.min() >= -0.5 and values.max() <= 2.5
    assert not ((values >= 0.5) & (values < 1.5)).any()
    assert abs((values < 0.5).float().mean().item() - 0.25) < 0.015
    assert values.unique().numel() > 19_000
    torch.manual_seed(9)
    first = sampler.sample(10)
    torch.manual_seed(9)
    torch.testing.assert_close(first, sampler.sample(10), rtol=0, atol=0)


@pytest.mark.parametrize("pdf", [
    [[0., 1.], [0., 0.]], [[0., 1.], [-1., 2.]],
    [[0., 0.], [1., 1.]], [[0., 1., 3.], [1., 1., 1.]],
    [[0., float("nan")], [1., 1.]], [[0.], [1.]],
])
def test_invalid_mean_pdf_is_rejected(pdf):
    with pytest.raises(ValueError):
        PatchMeanSampler(torch.tensor(pdf))
