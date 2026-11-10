import json

import pytest
import torch

from terrain_higan.projects.scale_invariant_upscaler.models import ScaleInvariantUpscaler
from terrain_higan.projects.scale_invariant_upscaler.export import save_generator_checkpoint, load_generator, export_generator


def test_checkpoint_round_trip(tmp_path):
    model = ScaleInvariantUpscaler()
    path = tmp_path / "generator.pt"
    normalization = {"mean_m": 1., "std_m": 2.}
    save_generator_checkpoint(model, path, normalization=normalization, training_z_levels=(10,))
    loaded = load_generator(path)
    inputs, noise = torch.randn(3, 1, 5, 5), torch.randn(3, 1, 15, 15)
    torch.testing.assert_close(loaded(inputs, noise), model(inputs, noise))
    assert torch.load(path, weights_only=True)["elevation_normalization"] == normalization
    assert torch.load(path, weights_only=True)["training_z_levels"] == (10,)


@pytest.mark.export
def test_pt2_onnx_parity_and_live_state(tmp_path):
    model = ScaleInvariantUpscaler().train()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    rng_state = torch.random.get_rng_state().clone()
    paths = export_generator(model, tmp_path, training_z_levels=(9, 7))
    assert model.training
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key])
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["inputs"]["noise"] == ["batch", 1, 15, 15]
    assert metadata["context_channels"] == 32
    assert metadata["packed_noise_shape"] == ["batch", 9, 5, 5]
    assert metadata["coordinates"]["shape"] == [1, 2, 15, 15]
    assert metadata["mean_preservation"] == "per_patch"
    assert metadata["residual_std_constraint"] is None
    assert metadata["training_z_levels"] == [9, 7]
    assert all(path.exists() for path in paths.values())


@pytest.mark.parametrize("format_version", [2, 3, 4])
def test_checkpoint_rejects_earlier_generator_architectures(tmp_path, format_version):
    checkpoint = tmp_path / "old.pt"
    torch.save({"format_version": format_version}, checkpoint)
    with pytest.raises(ValueError, match="Unsupported"):
        load_generator(checkpoint)
