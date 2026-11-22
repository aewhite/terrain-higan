"""Upscaler checkpoints carry the complete architecture and learned frequency."""

import json

import pytest
import torch
from safetensors.torch import save_file

from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import load_zn_map_upscaler, restore_upscaler_scalars, upscaler_layers
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig


def test_current_checkpoint_round_trip(tmp_path):
    from terrain_higan.inference.weights import load_upscaler

    model = ZnUpscalerModel(
        layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c3/k3 c2/k1 c1/k1",
    ).eval()
    with torch.no_grad():
        model.log_pixel_step.fill_(-3.0)
    path = tmp_path / "renamed.safetensors"
    metadata = {
        "layers": json.dumps(upscaler_layers(model)),
    }
    save_file(model.state_dict(), path, metadata=metadata)

    loaded = load_zn_map_upscaler(path)
    assert not loaded.training
    assert upscaler_layers(loaded) == upscaler_layers(model)
    torch.testing.assert_close(loaded.log_pixel_step, model.log_pixel_step)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    parents = torch.randn(2, 1, 13, 15) * 0.01
    noise = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(loaded(parents, noise), model(parents, noise), rtol=0, atol=0)
    inference = load_upscaler(path)
    torch.testing.assert_close(inference(parents, noise), model(parents, noise),
                               rtol=0, atol=1e-6)


def test_checkpoint_requires_model_metadata(tmp_path):
    from terrain_higan.inference.weights import load_upscaler

    model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
    path = tmp_path / "upscaler.safetensors"
    save_file(model.state_dict(), path, metadata={})
    with pytest.raises(KeyError, match="layers"):
        load_zn_map_upscaler(path)
    with pytest.raises(ValueError, match="Re-export the checkpoint"):
        load_upscaler(path)


def test_checkpoint_uses_shared_z0_units_without_dataset_files(tmp_path, monkeypatch):
    from terrain_higan import dataset_stats
    from terrain_higan.inference.weights import load_upscaler

    monkeypatch.setattr(dataset_stats, "DEFAULT_STATS_DIR", tmp_path / "no-dataset")
    dataset_stats.load_dataset_stats.cache_clear()
    model = ZnUpscalerModel(layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1").eval()
    for parameter in model._network.parameters():
        parameter.data.zero_()
    parent = torch.full((1, 1, 13, 13), 1.0)  # Same z0-normalized units at every level.
    noise = torch.zeros(1, 4, 13, 13)
    path = tmp_path / "upscaler.safetensors"
    save_file(model.state_dict(), path, metadata={
        "layers": json.dumps(upscaler_layers(model)),
    })
    loaded = load_zn_map_upscaler(path)
    inference = load_upscaler(path)
    torch.testing.assert_close(loaded(parent, noise), torch.ones(1, 1, 10, 10), rtol=0, atol=0)
    torch.testing.assert_close(inference(parent, noise), loaded(parent, noise))


@pytest.mark.parametrize("has_response_cache", [False, True])
def test_upscaler_scalars_restore_from_checkpoint_and_prefer_cache(tmp_path, has_response_cache):
    config = ZnUpscalerConfig(model_dir=tmp_path)
    model = ZnUpscalerModel(layer_specs=config.model_layer_specs)
    checkpoint = config.model_path
    checkpoint.parent.mkdir(parents=True)
    response = {"hs": 0.5}
    saved = {f"output_response.{name}": torch.tensor(value) for name, value in response.items()}
    saved["log_pixel_step"] = torch.tensor(-4.0)
    save_file(saved, checkpoint)
    if has_response_cache:
        response["hs"] = -1.0
        config.scalar_cache_path.write_text(json.dumps(response))

    source = restore_upscaler_scalars(model, config)
    assert source == (config.scalar_cache_path if has_response_cache else checkpoint)
    assert json.loads(config.scalar_cache_path.read_text()) == {**response, "log_pixel_step": -4.0}
    for name, value in response.items():
        assert getattr(model.output_response, name).item() == value
    assert model.log_pixel_step.item() == -4.0

    save_file({"log_pixel_step": torch.tensor(100.0)}, checkpoint)
    with torch.no_grad():
        model.log_pixel_step.zero_()
    assert restore_upscaler_scalars(model, config) == config.scalar_cache_path
    assert model.log_pixel_step.item() == -4.0
