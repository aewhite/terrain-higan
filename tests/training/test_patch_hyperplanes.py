import pytest
import torch

from terrain_higan.etopo.normalization import ELEVATION_MEAN_M, ELEVATION_STD_M
from terrain_higan.training.patch_hyperplanes import PatchHyperplanes, sorted_hyperplane_loss


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def probes(request):
    if request.param == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return PatchHyperplanes({
        "format_version": 1, "preprocessing": "asinh_patch_deviations",
        "z_level": 0, "patch_shape": [1, 3, 3], "hyperplane_count": 9,
        "elevation_mean_m": ELEVATION_MEAN_M, "elevation_std_m": ELEVATION_STD_M,
        "directions": torch.eye(9), "projection_means": torch.zeros(9),
        "projection_stds": torch.ones(9), "patch_deviation_divisor": 0.2,
    }, z_level=0, patch_size=3).to(request.param)


def test_refresh_calibrates_shared_directions_and_preserves_generator_gradients(probes):
    real = torch.randn(64, 1, 3, 3, device=probes.directions.device, requires_grad=True)
    normalized = probes.normalize(real)
    old_directions = probes.directions.clone()
    divisor = probes.patch_deviation_divisor.clone()
    probes.refresh(normalized)
    assert not torch.equal(old_directions, probes.directions)
    torch.testing.assert_close(probes.directions.norm(dim=1), torch.ones_like(probes.projection_stds))
    scores = probes(normalized)
    torch.testing.assert_close(scores.mean(0), torch.zeros_like(probes.projection_means), atol=1e-6, rtol=0)
    torch.testing.assert_close(scores.std(0, correction=0), torch.ones_like(probes.projection_stds))

    generated = torch.randn_like(real, requires_grad=True)
    fake_scores = probes(probes.normalize(generated))
    expected = (probes.normalize(generated).flatten(1) @ probes.directions.T - probes.projection_means) / probes.projection_stds
    torch.testing.assert_close(fake_scores, expected)
    sorted_hyperplane_loss(fake_scores, scores).backward()
    assert real.grad is None
    assert generated.grad.isfinite().all() and generated.grad.abs().sum() > 0
    assert not list(probes.parameters())
    assert all(not buffer.requires_grad for buffer in probes.buffers())
    torch.testing.assert_close(probes.patch_deviation_divisor, divisor)

    old_directions = probes.directions.clone()
    probes.refresh(normalized)
    assert not torch.equal(old_directions, probes.directions)


@pytest.mark.parametrize("batch_size", [1, 16])
def test_flat_reals_have_finite_scores_loss_and_gradients(probes, batch_size):
    real = torch.zeros(batch_size, 1, 3, 3, device=probes.directions.device)
    probes.refresh(probes.normalize(real))
    real_scores = probes(probes.normalize(real))
    assert real_scores.isfinite().all()
    generated = torch.randn_like(real, requires_grad=True)
    loss = sorted_hyperplane_loss(probes(probes.normalize(generated)), real_scores)
    assert loss.isfinite()
    loss.backward()
    assert generated.grad.isfinite().all()
