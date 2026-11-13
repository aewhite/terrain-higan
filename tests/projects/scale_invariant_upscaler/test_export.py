import json
import subprocess

import pytest
import torch

from terrain_higan.projects.scale_invariant_upscaler.models import ScaleInvariantUpscaler
from terrain_higan.projects.scale_invariant_upscaler.export import save_generator_checkpoint, load_generator, export_generator


@pytest.fixture(params=(1, 2))
def cpu_threads(request):
    previous = torch.get_num_threads()
    torch.set_num_threads(request.param)
    try:
        yield request.param
    finally:
        torch.set_num_threads(previous)


def test_checkpoint_round_trip(tmp_path):
    model = ScaleInvariantUpscaler(z_level=9)
    model.set_patch_scale(11, 42.)
    path = tmp_path / "generator.pt"
    normalization = {"mean_m": 1., "std_m": 2.}
    save_generator_checkpoint(model, path, normalization=normalization, training_z_levels=(10,))
    loaded = load_generator(path, expected_normalization=normalization)
    assert loaded.z_level == 9
    assert loaded.residual_divisor == model.residual_divisor
    assert loaded.patch_scale_by_z[11] == 42.
    inputs, noise = torch.randn(3, 1, 5, 5), torch.randn(3, 1, 15, 15)
    torch.testing.assert_close(loaded(inputs, noise, torch.full((3,), 9)), model(inputs, noise, torch.full((3,), 9)))
    levels = torch.tensor([8, 11, 10])
    torch.testing.assert_close(loaded.patch_scales(levels), model.patch_scales(levels))
    torch.testing.assert_close(loaded(inputs, noise, levels), model(inputs, noise, levels))
    assert torch.load(path, weights_only=True)["elevation_normalization"] == normalization
    assert torch.load(path, weights_only=True)["training_z_levels"] == (10,)
    with pytest.raises(ValueError, match="normalization differs"):
        load_generator(path, expected_normalization={"mean_m": 0., "std_m": 2.})


@pytest.mark.export
def test_pt2_onnx_parity_and_live_state(tmp_path, cpu_threads):
    model = ScaleInvariantUpscaler(z_level=9).train()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    rng_state = torch.random.get_rng_state().clone()
    paths = export_generator(model, tmp_path, training_z_levels=(9, 7))
    assert torch.get_num_threads() == cpu_threads
    assert model.training
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key])
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["inputs"]["noise"] == ["batch", 1, 15, 15]
    assert metadata["inputs"]["z_levels"] == ["batch"]
    assert metadata["encoder_context"] == ["mean"]
    assert metadata["critic_context"] == ["mean"]
    assert metadata["context_channels"] == 32
    assert metadata["packed_noise_shape"] == ["batch", 9, 5, 5]
    assert metadata["coordinates"]["shape"] == [1, 2, 15, 15]
    assert metadata["mean_preservation"] == "per_parent_cell"
    assert metadata["architecture"] == json.loads(json.dumps(model.architecture))
    assert metadata["residual_divisor"] == model.residual_divisor
    assert metadata["residual_output_scale"] == 1 / model.residual_divisor
    assert metadata["baseline_interpolation"] == dict(
        mode="nearest", scale_factor=2, mean_preservation="per_parent_cell",
    )
    assert metadata["residual_std_constraint"] is None
    assert metadata["training_z_levels"] == [9, 7]
    assert metadata["validation_cpu_threads"] == 1
    assert all(path.exists() for path in paths.values())


@pytest.mark.parametrize("format_version", [2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_checkpoint_rejects_earlier_generator_architectures(tmp_path, format_version):
    checkpoint = tmp_path / "old.pt"
    torch.save({"format_version": format_version}, checkpoint)
    with pytest.raises(ValueError, match=f"checkpoint format {format_version}") as error:
        load_generator(checkpoint)
    assert str(checkpoint.resolve()) in str(error.value)
    assert "expected format 11" in str(error.value)
    assert "latest" in str(error.value)


@pytest.mark.export
def test_failed_export_restores_threads_and_preserves_published_files(tmp_path, monkeypatch, cpu_threads):
    from terrain_higan.projects.scale_invariant_upscaler import export

    model = ScaleInvariantUpscaler().train()
    published = tmp_path / "generator.onnx"
    published.write_bytes(b"previous export")

    def fail(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout="simulated ONNX export failure\n")

    monkeypatch.setattr(export.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        export_generator(model, tmp_path)
    assert model.training
    assert torch.get_num_threads() == cpu_threads
    assert published.read_bytes() == b"previous export"
    assert (tmp_path / "export.log").read_text() == "simulated ONNX export failure\n"
    assert not list(tmp_path.glob(".export-*"))
