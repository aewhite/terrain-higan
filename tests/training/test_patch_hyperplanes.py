from terrain_higan.dataset_stats import TERRAIN_STATS
import pytest
import torch

from terrain_higan.training.patch_hyperplanes import RandomHyperplanes, PatchHyperplanes, sorted_hyperplane_loss


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def probes(request):
    if request.param == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return PatchHyperplanes(z_level=0, patch_size=3).to(request.param)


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


@pytest.mark.parametrize("patch_size", [3, 10])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_raw_projections_preserve_scale_gradients_and_buffer_state(monkeypatch, patch_size, device):
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from terrain_higan.training import patch_hyperplanes

    def no_calibration():
        raise AssertionError("Raw projections must not load z-level calibration")

    class NoStats:
        def __getitem__(self, level):
            no_calibration()

    monkeypatch.setattr(patch_hyperplanes, "TERRAIN_STATS", NoStats())
    monkeypatch.setattr(patch_hyperplanes, "load_elevation_normalization", no_calibration)
    raw = RandomHyperplanes(patch_size=patch_size, count=5).to(device)
    raw.refresh()
    before = raw.directions.clone()
    torch.testing.assert_close(raw.directions.norm(dim=1), torch.ones(5, device=device))
    assert not list(raw.parameters())
    assert set(raw.state_dict()) == {"directions"}
    patches = torch.randn(6, 1, patch_size, patch_size, device=device, requires_grad=True)
    scores = raw(patches)
    assert scores.shape == (6, 5)
    torch.testing.assert_close(raw(patches * 3), scores * 3)
    scores.sum().backward()
    expected_gradient = raw.directions.sum(0).reshape(1, 1, patch_size, patch_size).expand_as(patches)
    torch.testing.assert_close(patches.grad, expected_gradient)
    restored = RandomHyperplanes(patch_size=patch_size, count=5).to(device)
    restored.load_state_dict(raw.state_dict(), strict=True)
    torch.testing.assert_close(restored(patches), scores)
    raw.refresh()
    assert not torch.equal(raw.directions, before)


def test_raw_constructor_and_refresh_preserve_previous_rng_sequence():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(49)
        before = torch.get_rng_state().clone()
        raw = RandomHyperplanes(patch_size=10, count=5)
        assert torch.equal(before, torch.get_rng_state())
        raw.refresh()
        actual_rng = torch.get_rng_state().clone()
        torch.set_rng_state(before)
        expected = torch.nn.functional.normalize(torch.randn(5, 100), dim=1)
        torch.testing.assert_close(raw.directions, expected, rtol=0, atol=0)
        assert torch.equal(actual_rng, torch.get_rng_state())


def test_calibrated_wrapper_preserves_legacy_initialization_and_state_keys():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(49)
        expected = torch.nn.functional.normalize(torch.randn(5, 9), dim=1)
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(49)
        calibrated = PatchHyperplanes(z_level=0, patch_size=3, count=5)
        torch.testing.assert_close(calibrated.directions, expected, rtol=0, atol=0)
        assert torch.equal(expected_rng, torch.get_rng_state())
    assert set(calibrated.state_dict()) == {
        "directions", "projection_means", "projection_stds", "patch_deviation_divisor",
    }
    legacy_state = {
        "directions": expected,
        "projection_means": torch.arange(5.), "projection_stds": torch.arange(1., 6.),
        "patch_deviation_divisor": torch.tensor(TERRAIN_STATS[0].patch_deviation_divisor),
    }
    calibrated.load_state_dict(legacy_state, strict=True)
    normalized = torch.randn(4, 1, 3, 3)
    expected_scores = (normalized.flatten(1) @ expected.T - legacy_state["projection_means"]) / legacy_state["projection_stds"]
    torch.testing.assert_close(calibrated(normalized), expected_scores)
