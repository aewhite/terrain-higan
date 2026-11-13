"""Current upscaler checkpoints carry the complete architecture and frequencies."""

import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import load_zn_map_upscaler


@pytest.mark.parametrize("z_level", [1, 11, 20])
def test_current_checkpoint_round_trip(tmp_path, z_level):
    from terrain_higan.inference.weights import load_upscaler

    model = ZnUpscalerModel(
        z_level=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c3/k3 c2/k1 c1/k1",
    ).eval()
    path = tmp_path / "renamed.safetensors"
    metadata = {
        "stats": json.dumps(asdict(model.stats)), "normalization": json.dumps(asdict(model.normalization)),
        "layer_specs": model.layer_specs,
        "sin_cos_frequencies": json.dumps(model.sin_cos_frequencies),
    }
    save_file(model.state_dict(), path, metadata=metadata)

    loaded = load_zn_map_upscaler(path)
    assert loaded._z_level == z_level
    assert not loaded.training
    assert loaded.layer_specs == model.layer_specs
    assert loaded.sin_cos_frequencies == model.sin_cos_frequencies
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    parents = torch.randn(2, 1, 13, 15) * 0.01
    noise = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(loaded(parents, noise), model(parents, noise), rtol=0, atol=0)
    inference = load_upscaler(path, checkpoint_zoom=z_level)
    torch.testing.assert_close(inference(parents, noise, destination_zoom=z_level), model(parents, noise),
                               rtol=0, atol=1e-6)


@pytest.mark.parametrize("missing_field", ["stats", "normalization", "layer_specs", "sin_cos_frequencies"])
def test_checkpoint_requires_model_metadata(tmp_path, missing_field):
    model = ZnUpscalerModel(z_level=1, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
    metadata = {
        "stats": json.dumps(asdict(model.stats)), "normalization": json.dumps(asdict(model.normalization)),
        "layer_specs": model.layer_specs,
        "sin_cos_frequencies": json.dumps(model.sin_cos_frequencies),
    }
    del metadata[missing_field]
    path = tmp_path / "upscaler.safetensors"
    save_file(model.state_dict(), path, metadata=metadata)
    with pytest.raises(KeyError, match=missing_field):
        load_zn_map_upscaler(path)


def test_checkpoint_uses_shared_z0_units_without_dataset_files(tmp_path, monkeypatch):
    from dataclasses import replace
    from terrain_higan import dataset_stats
    from terrain_higan.inference.weights import load_upscaler

    previous = replace(dataset_stats.TERRAIN_STATS[0], elevation_mean_m=-100, elevation_std_m=50)
    target = replace(dataset_stats.TERRAIN_STATS[1], elevation_mean_m=200, elevation_std_m=20)
    normalization = dataset_stats.ElevationNormalization(previous.elevation_mean_m, previous.elevation_std_m)
    model = ZnUpscalerModel(z_level=1, stats=target, normalization=normalization,
                           layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1").eval()
    for parameter in model._network.parameters():
        parameter.data.zero_()
    parent = torch.full((1, 1, 13, 13), 1.0)  # Same z0-normalized units at every level.
    noise = torch.zeros(1, 4, 13, 13)
    path = tmp_path / "upscaler.safetensors"
    save_file(model.state_dict(), path, metadata={
        "layer_specs": model.layer_specs, "sin_cos_frequencies": json.dumps(model.sin_cos_frequencies),
        "stats": json.dumps(asdict(target)), "normalization": json.dumps(asdict(normalization)),
    })
    monkeypatch.setattr(dataset_stats, "DEFAULT_STATS_DIR", tmp_path / "no-dataset")
    dataset_stats.load_dataset_stats.cache_clear()
    loaded = load_zn_map_upscaler(path)
    inference = load_upscaler(path, checkpoint_zoom=1)
    torch.testing.assert_close(loaded(parent, noise), torch.ones(1, 1, 10, 10), rtol=0, atol=0)
    torch.testing.assert_close(inference(parent, noise, destination_zoom=1), loaded(parent, noise))
    assert loaded.stats == target and loaded.normalization == normalization
