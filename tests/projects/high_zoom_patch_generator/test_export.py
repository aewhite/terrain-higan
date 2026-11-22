import json

import numpy as np
import pytest
import torch

from terrain_higan.projects.high_zoom_patch_generator.export import save_generator, load_generator, export_generator
from terrain_higan.projects.high_zoom_patch_generator.generate_maps import generate_maps
from terrain_higan.projects.high_zoom_patch_generator.models import HighZoomGenerator


def resources():
    return dict(z_level=11, normalization=dict(mean_m=-2000., std_m=2400.),
                calibration=dict(mean_pdf=torch.stack((torch.linspace(-1, 1, 32), torch.ones(32)))),
                provenance=dict(refiner=dict(path="frozen.pt", sha256="test")))


def test_frozen_checkpoint_needs_no_refiner_or_training_calibration(tmp_path, monkeypatch):
    model = HighZoomGenerator()
    with torch.no_grad():
        model.sinh_scale.fill_(-1.2)
        model.output_scale.fill_(-0.4)
    path = tmp_path / "generator.pt"
    save_generator(model, path, **resources())

    def no_training_resources(*args, **kwargs):
        raise AssertionError("Standalone generation must not load training resources")

    monkeypatch.setattr("terrain_higan.dataset_stats.load_elevation_normalization", no_training_resources)
    rng = torch.get_rng_state().clone()
    loaded = load_generator(path, expected_normalization=resources()["normalization"])
    assert torch.equal(rng, torch.get_rng_state())
    assert not loaded.training and not any(parameter.requires_grad for parameter in loaded.parameters())
    torch.testing.assert_close(loaded.sinh_scale, model.sinh_scale)
    torch.testing.assert_close(loaded.output_scale, model.output_scale)
    noise, mean = torch.randn(3, 1, 34, 34), torch.randn(3, 1)
    torch.testing.assert_close(loaded(noise, mean), model(noise, mean))
    with pytest.raises(ValueError, match="normalization differs"):
        load_generator(path, expected_normalization=dict(mean_m=0., std_m=1.))


@pytest.mark.export
def test_dynamic_batch_spatial_export_preserves_live_model_and_rng(tmp_path):
    model = HighZoomGenerator().train()
    with torch.no_grad():
        model.sinh_scale.fill_(-0.8)
        model.output_scale.fill_(0.3)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    paths = export_generator(model, tmp_path, **resources())
    assert model.training and torch.equal(rng, torch.get_rng_state())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["halo"] == 8 and metadata["receptive_field"] == 17
    assert metadata["format_version"] == 3
    assert metadata["reconstruction"] == "mean_context + exp(output_scale) * sinh(network_output * exp(sinh_scale))"
    exported = torch.export.load(paths["pt2"]).module()
    for count, height, width in ((1, 26, 28), (3, 42, 40)):
        noise, mean = torch.randn(count, 1, height, width), torch.randn(count, 1)
        with torch.inference_mode():
            actual = exported(noise, mean)
            assert actual.shape == (count, 1, height - 16, width - 16)
            torch.testing.assert_close(actual, model(noise, mean))


@pytest.mark.export
def test_failed_export_keeps_previous_published_files(tmp_path, monkeypatch):
    previous = tmp_path / "generator.pt2"
    previous.write_bytes(b"previous")

    def fail(*args, **kwargs):
        raise RuntimeError("simulated parity failure")

    monkeypatch.setattr(torch.testing, "assert_close", fail)
    with pytest.raises(RuntimeError, match="simulated parity"):
        export_generator(HighZoomGenerator(), tmp_path, **resources())
    assert previous.read_bytes() == b"previous"
    assert not (tmp_path / "generator.pt").exists()
    assert not list(tmp_path.glob(".export-*"))


def test_map_materialization_is_reproducible_separate_and_records_units(tmp_path):
    checkpoint = tmp_path / "generator.pt"
    save_generator(HighZoomGenerator(), checkpoint, **resources())
    rng = torch.get_rng_state().clone()
    first = generate_maps(checkpoint, tmp_path / "first", total_samples=5, map_size=12, batch_size=2, file_batch_size=3)
    assert torch.equal(rng, torch.get_rng_state())
    second = generate_maps(checkpoint, tmp_path / "second", total_samples=5, map_size=12, batch_size=2, file_batch_size=3)
    for name, count in (("maps_000000.npy", 3), ("maps_000001.npy", 2)):
        a, b = np.load(first / name), np.load(second / name)
        assert a.shape == (count, 1, 12, 12)
        np.testing.assert_array_equal(a, b)
    metadata = json.loads((first / "metadata.json").read_text())
    assert metadata["z_level"] == 11
    assert metadata["elevation_normalization"] == resources()["normalization"]
    assert metadata["generator_sha256"]
    with pytest.raises(FileExistsError, match="must be empty"):
        generate_maps(checkpoint, first)


@pytest.mark.parametrize("format_version", [1, 2])
def test_old_output_scale_checkpoints_are_rejected(tmp_path, format_version):
    path = tmp_path / "old.pt"
    torch.save(dict(format_version=format_version, model_type="high_zoom_patch_generator"), path)
    with pytest.raises(ValueError, match="Unsupported high-zoom generator checkpoint"):
        load_generator(path)
