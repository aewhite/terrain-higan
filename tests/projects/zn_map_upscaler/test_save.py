"""Upscaler checkpoints carry the complete architecture and calibrated frequency."""

import json

import pytest
import torch
from safetensors.torch import save_file

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import load_zn_map_upscaler, upscaler_layers


def test_current_checkpoint_round_trip(tmp_path):
    from terrain_higan.inference.weights import load_upscaler

    model = ZnUpscalerModel(
        layer_specs="c8/k5 c4/k3/d2 c3/k5 c1/k3",
        calibration=TEST_UPSCALER_CALIBRATION,
    ).eval()
    with torch.no_grad():
        model.cardinal_difference_asinh_divisor.fill_(0.3)
    path = tmp_path / "renamed.safetensors"
    metadata = {
        "layers": json.dumps(upscaler_layers(model)),
    }
    save_file(model.state_dict(), path, metadata=metadata)

    loaded = load_zn_map_upscaler(path)
    assert not loaded.training
    assert upscaler_layers(loaded) == upscaler_layers(model)
    torch.testing.assert_close(loaded.cardinal_difference_asinh_divisor, model.cardinal_difference_asinh_divisor)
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

    model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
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
    model = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION).eval()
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
