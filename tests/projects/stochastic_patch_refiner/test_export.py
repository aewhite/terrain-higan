import json

import pytest
import torch
from torch.nn import functional as F

from terrain_higan.projects.stochastic_patch_refiner.export import FORMAT_VERSION, save_generator, load_generator, export_generator
from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner


def test_checkpoint_is_frozen_self_contained_and_preserves_rng(tmp_path, monkeypatch):
    model = PatchRefiner(residual_vs=0.8, residual_vh=7).eval()
    path = tmp_path / "generator.pt"
    normalization = {"mean_m": -2000., "std_m": 2500.}
    save_generator(model, path, normalization=normalization)

    def no_calibration():
        raise AssertionError("Frozen inference must not consult training calibration")

    monkeypatch.setattr("terrain_higan.dataset_stats.load_elevation_normalization", no_calibration)
    rng = torch.get_rng_state().clone()
    loaded = load_generator(path, expected_normalization=normalization)
    assert torch.equal(rng, torch.get_rng_state())
    assert not loaded.training
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
    assert loaded.elevation_normalization == normalization
    assert loaded.residual_vs.item() == 0.8
    assert loaded.residual_vh.item() == 7
    parent = torch.randn(3, 1, 5, 5)
    mean, noise = parent.mean((2, 3)), torch.randn(3, *model.noise_shape)
    torch.testing.assert_close(loaded(parent, mean, noise), model(parent, mean, noise))
    with pytest.raises(ValueError, match="normalization differs"):
        load_generator(path, expected_normalization={"mean_m": 0., "std_m": 1.})
    # Frozen parameters alone still allow input gradients; detached reference
    # inference must disable those as well.
    with torch.no_grad():
        reference = loaded(parent.requires_grad_(), mean, noise)
    assert not reference.requires_grad


def test_checkpoint_rejects_other_models(tmp_path):
    path = tmp_path / "other.pt"
    torch.save({"model_type": "other", "format_version": 1}, path)
    with pytest.raises(ValueError, match="Unsupported"):
        load_generator(path)


@pytest.mark.parametrize("version", range(1, FORMAT_VERSION))
def test_checkpoint_rejects_previous_architectures(tmp_path, version):
    path = tmp_path / "previous.pt"
    torch.save({"model_type": "stochastic_patch_refiner", "format_version": version}, path)
    with pytest.raises(ValueError, match=rf"expected format {FORMAT_VERSION}.*Retrain"):
        load_generator(path)


@pytest.mark.export
@pytest.mark.parametrize("z_level", [1, 3, 5, 10, 11])
def test_dynamic_pt2_parity_and_original_state(tmp_path, z_level):
    model = PatchRefiner(z_level, residual_vs=1.5, residual_vh=3).train()
    size = model.parent_size
    before = {name: value.clone() for name, value in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    paths = export_generator(model, tmp_path, normalization={"mean_m": -2000., "std_m": 2500.})
    assert model.training
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["inputs"]["mean_context"] == ["batch", 1]
    assert metadata["mean_preservation"] == "per_parent_cell"
    assert metadata["inputs"]["noise"] == ["batch", 9, size, size]
    assert metadata["output"] == ["batch", 1, 2 * size, 2 * size]
    assert metadata["training_z_levels"] == [z_level]
    assert metadata["context"] == ["mean", "log_std"]
    assert metadata["std_correction"] == 0
    assert metadata["format_version"] == FORMAT_VERSION
    assert metadata["architecture"] == dict(z_level=z_level, residual_vs=1.5, residual_vh=3)
    assert metadata["context_encoder_output"] == ["batch", 32, 1, 1]
    assert metadata["context_projection"] == dict(input_channels=34, output_channels=16, kernel_size=1)
    assert metadata["decoder_context_channels"] == 16
    assert metadata["decoder_input_channels"] == 4
    assert metadata["coordinates"] == dict(channels=["x", "y"], range=[-1., 1.], shape=[1, 2, 3 * size, 3 * size])
    exported = torch.export.load(paths["pt2"]).module()
    model.eval()
    for count in (1, 5):
        parent = torch.randn(count, 1, size, size)
        mean, noise = parent.mean((2, 3)), torch.randn(count, *model.noise_shape)
        with torch.inference_mode():
            actual = exported(parent, mean, noise)
            assert isinstance(actual, torch.Tensor)
            torch.testing.assert_close(actual, model(parent, mean, noise))
            torch.testing.assert_close(F.avg_pool2d(actual, 2), parent, rtol=1e-5, atol=2e-6)


@pytest.mark.export
def test_failed_export_preserves_existing_artifacts(tmp_path, monkeypatch):
    path = tmp_path / "generator.pt2"
    path.write_bytes(b"previous artifact")

    def fail(*args, **kwargs):
        raise RuntimeError("simulated parity failure")

    monkeypatch.setattr(torch.testing, "assert_close", fail)
    with pytest.raises(RuntimeError, match="simulated parity"):
        export_generator(PatchRefiner(), tmp_path,
                          normalization={"mean_m": 0., "std_m": 1.})
    assert path.read_bytes() == b"previous artifact"
    assert not (tmp_path / "generator.pt").exists()
    assert not list(tmp_path.glob(".export-*"))
