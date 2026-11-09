from dataclasses import asdict
import json

import torch
import pytest
from safetensors.torch import save_file

from terrain_higan.constants import TERRAIN_STATS
from terrain_higan.inference.models import Upscaler, Z0Generator
from terrain_higan.inference.constants import residual_scale
from terrain_higan.inference.weights import load_upscaler
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel


def test_z0_generator_uses_current_checkpoint_layout() -> None:
    model = Z0Generator()
    assert tuple(model(torch.randn(2, 1, 32, 33)).shape) == (2, 1, 16, 17)
    assert "context_network.0.weight" in model.state_dict()
    assert "finalization_network.6.weight" in model.state_dict()


def test_inference_upscaler_returns_elevation_only() -> None:
    model = Upscaler(checkpoint_zoom=1, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c8/k3 c8/k3 c1/k1")
    output = model(torch.randn(2, 1, 16, 17), torch.randn(2, 4, 16, 17), destination_zoom=1)

    assert isinstance(output, torch.Tensor)
    assert tuple(output.shape) == (2, 1, 16, 18)


@pytest.mark.parametrize("layer_specs", [
    "c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1",
    "c8/k3 c8/k3/d2 shuffle/2 c4/k3 c3/k3 c2/k1 c1/k1",
])
def test_inference_loader_preserves_current_checkpoint(tmp_path, layer_specs) -> None:
    training_model = ZnUpscalerModel(z_level=1, layer_specs=layer_specs).eval()
    path = tmp_path / "upscaler.safetensors"
    save_file(training_model.state_dict(), path, metadata={
        "stats": json.dumps(asdict(training_model.stats)),
        "normalization": json.dumps(asdict(training_model.normalization)),
        "layer_specs": training_model.layer_specs,
        "sin_cos_frequencies": json.dumps(training_model.sin_cos_frequencies),
    })

    loaded = load_upscaler(path, checkpoint_zoom=1)
    assert loaded.sin_cos_frequencies == training_model.sin_cos_frequencies

    input_map = torch.randn(2, 1, 13, 15) * 0.01
    noise = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(
        loaded(input_map, noise, destination_zoom=1), training_model(input_map, noise),
        rtol=0, atol=1e-6,
    )


def test_inference_loader_uses_complete_layer_spec_metadata(tmp_path) -> None:
    # Move the extra 1x1 feature layer before the last two 3x3 convolutions.
    # Loading must obey the stored spec, including the convolution kernel order.
    layer_specs = "c8/k3 c8/k3/d2 shuffle/2 c4/k1 c3/k3 c2/k3 c1/k1"
    frequencies = (0.37, 2.96)
    training = ZnUpscalerModel(z_level=1, layer_specs=layer_specs, sin_cos_frequencies=frequencies).eval()
    path = tmp_path / "upscaler.safetensors"
    save_file(training.state_dict(), path, metadata={
        "stats": json.dumps(asdict(training.stats)), "normalization": json.dumps(asdict(training.normalization)),
        "layer_specs": layer_specs, "sin_cos_frequencies": json.dumps(frequencies),
    })
    loaded = load_upscaler(path, checkpoint_zoom=1)
    assert loaded.layer_specs == layer_specs
    assert loaded.sin_cos_frequencies == frequencies
    assert isinstance(training._network[-1], torch.nn.Conv2d)
    assert training._network[-1].out_channels == 1
    parents = torch.randn(2, 1, 13, 15) * 0.01
    noise = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(loaded(parents, noise, destination_zoom=1), training(parents, noise), rtol=0, atol=1e-6)


@pytest.mark.parametrize("zoom", range(1, 21))
def test_inference_uses_shared_terrain_statistics(zoom: int) -> None:
    model = Upscaler(checkpoint_zoom=zoom, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c8/k3 c8/k3 c1/k1")
    stats = TERRAIN_STATS[zoom]
    assert residual_scale(zoom) == stats.residual_divisor


@pytest.mark.parametrize("zoom", range(1, 21))
def test_inference_upscaler_matches_training_model(zoom: int) -> None:
    training_model = ZnUpscalerModel(z_level=zoom, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c8/k3 c8/k3 c1/k1").eval()
    inference_model = Upscaler(checkpoint_zoom=zoom, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c8/k3 c8/k3 c1/k1").eval()
    inference_model.load_state_dict(training_model.state_dict())
    input_map = torch.randn(1, 1, 16, 17)
    noise = torch.randn(1, 4, 16, 17)

    with torch.inference_mode():
        expected = training_model(input_map, noise)
        actual = inference_model(input_map, noise, destination_zoom=zoom)

    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("mismatch", [False, True])
def test_weight_chain_requires_one_z0_normalization(tmp_path, monkeypatch, mismatch):
    from dataclasses import replace
    from terrain_higan import dataset_stats
    from terrain_higan.inference import TerrainWorld
    from terrain_higan.projects.z0_generator.models import Z0Generator as TrainingZ0

    z0 = TrainingZ0()
    normalization = (replace(z0.normalization, mean_m=z0.normalization.mean_m + 1)
                     if mismatch else z0.normalization)
    upscaler = ZnUpscalerModel(z_level=1, normalization=normalization,
                              layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
    base_path, upscaler_path = tmp_path / "base.safetensors", tmp_path / "upscaler.safetensors"
    save_file(z0.state_dict(), base_path, metadata={
        "stats": json.dumps(asdict(z0.stats)), "normalization": json.dumps(asdict(z0.normalization)),
    })
    save_file(upscaler.state_dict(), upscaler_path, metadata={
        "stats": json.dumps(asdict(upscaler.stats)), "normalization": json.dumps(asdict(upscaler.normalization)),
        "layer_specs": upscaler.layer_specs, "sin_cos_frequencies": json.dumps(upscaler.sin_cos_frequencies),
    })
    monkeypatch.setattr(dataset_stats, "DEFAULT_STATS_DIR", tmp_path / "no-datasets")
    dataset_stats.load_dataset_stats.cache_clear()
    if mismatch:
        with pytest.raises(ValueError, match="same z0"):
            TerrainWorld.from_weights(seed=1, z0_path=base_path, upscaler_paths={1: upscaler_path})
    else:
        world = TerrainWorld.from_weights(seed=1, z0_path=base_path, upscaler_paths={1: upscaler_path})
        assert world.elevation_normalization() == z0.normalization
