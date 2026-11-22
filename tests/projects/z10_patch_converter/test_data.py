"""Exercise the loader with tiny physical shards and analysis artifacts."""
import pytest
import torch

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.projects.z10_patch_converter.data import RealPatchLoader
from terrain_higan.projects.z10_patch_converter.data import select_patches


def test_loader_reads_both_levels_and_loops(tmp_path):
    normalization = load_elevation_normalization()
    expected = {}
    for z in (9, 10):
        directory = tmp_path / f"z{z}" / "10x10"
        directory.mkdir(parents=True)
        patches = torch.arange(400, dtype=torch.float32).reshape(4, 1, 10, 10) + z * 100
        (directory / "shard-000").write_bytes(patches.numpy().tobytes())
        expected[z] = (patches - normalization.mean_m) / normalization.std_m
        torch.save(torch.tensor([[-10., 10.], [1., 1.]]),
                   tmp_path / f"z{z}" / "patch_mean_pdf.pt")
    loader = RealPatchLoader(patches_per_batch=4, candidates_per_level=4,
                             base_dir=tmp_path, analysis_dir=tmp_path, augment=False)
    stream = iter(loader)
    for _ in range(3):
        batch = next(stream)
        for z, actual in ((9, batch.z9), (10, batch.z10)):
            assert actual.shape == (4, 1, 10, 10)
            assert actual.device.type == "cpu"
            order = actual[:, 0, 0, 0].argsort()
            torch.testing.assert_close(actual[order], expected[z])


def test_selection_discards_flat_patches_and_preserves_means_under_augmentation():
    candidates = torch.arange(400, dtype=torch.float32).reshape(4, 1, 10, 10)
    candidates[0] = 0
    pdf = torch.tensor([[-1000., 1000.], [1., 1.]])
    selected = select_patches(candidates, pdf, 3)
    torch.testing.assert_close(selected.mean((1, 2, 3)).sort().values,
                               candidates[1:].mean((1, 2, 3)))
    assert (selected.amax((1, 2, 3)) > selected.amin((1, 2, 3))).all()
    with pytest.raises(ValueError, match="std >= 1e-12"):
        select_patches(candidates, pdf, 4)


def test_selection_filters_low_std_before_mean_balancing():
    pattern = torch.cat((-torch.ones(50), torch.ones(50))).reshape(1, 1, 10, 10).double()
    candidates = pattern * torch.tensor([0., 0.9e-12, 1.1e-12, 2e-12], dtype=torch.float64)[:, None, None, None]
    pdf = torch.tensor([[-1., 1.], [1., 1.]], dtype=torch.float64)
    selected = select_patches(candidates, pdf, 2, augment=False)
    torch.testing.assert_close(selected.std((1, 2, 3), correction=0).sort().values,
                               candidates[2:].std((1, 2, 3), correction=0))
    with pytest.raises(ValueError, match="std >= 1e-12"):
        select_patches(candidates, pdf, 3)


def test_selection_can_generate_all_rotations_and_reflections(monkeypatch):
    candidates = torch.arange(100, dtype=torch.float32).reshape(1, 1, 10, 10).repeat(8, 1, 1, 1)
    pdf = torch.tensor([[-1000., 1000.], [1., 1.]])
    monkeypatch.setattr("terrain_higan.training.real_patches.torch.randint",
                        lambda *args, **kwargs: torch.arange(8, device=kwargs["device"]).reshape(8, 1, 1, 1))
    selected = select_patches(candidates, pdf, 8)
    assert len(torch.unique(selected.flatten(1), dim=0)) == 8
    torch.testing.assert_close(selected.flatten(1).sort(dim=1).values, candidates.flatten(1))
