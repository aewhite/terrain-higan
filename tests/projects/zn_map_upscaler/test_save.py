"""Current upscaler checkpoints carry the complete architecture and frequencies."""

import json

import pytest
import torch
from safetensors.torch import save_file

from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import load_zn_map_upscaler


@pytest.mark.parametrize("z_level", [1, 11, 20])
def test_current_checkpoint_round_trip(tmp_path, z_level):
    model = ZnUpscalerModel(
        z_level=z_level, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c3/k3 c2/k1 c1/k1",
    ).eval()
    label = f"z{z_level}{'s' if z_level > 10 else ''}"
    path = tmp_path / label / "latest/upscaler.safetensors"
    path.parent.mkdir(parents=True)
    save_file(model.state_dict(), path, metadata={
        "layer_specs": model.layer_specs,
        "sin_cos_frequencies": json.dumps(model.sin_cos_frequencies),
    })

    loaded = load_zn_map_upscaler(path)
    assert not loaded.training
    assert loaded.layer_specs == model.layer_specs
    assert loaded.sin_cos_frequencies == model.sin_cos_frequencies
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    parents = torch.randn(2, 1, 13, 15) * 0.01
    noise = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(loaded(parents, noise), model(parents, noise), rtol=0, atol=0)


@pytest.mark.parametrize("missing_field", ["layer_specs", "sin_cos_frequencies"])
def test_checkpoint_requires_model_metadata(tmp_path, missing_field):
    model = ZnUpscalerModel(z_level=1, layer_specs="c8/k3 c8/k3/d2 shuffle/2 c4/k3 c2/k3 c1/k1")
    metadata = {
        "layer_specs": model.layer_specs,
        "sin_cos_frequencies": json.dumps(model.sin_cos_frequencies),
    }
    del metadata[missing_field]
    path = tmp_path / "upscaler.safetensors"
    save_file(model.state_dict(), path, metadata=metadata)
    with pytest.raises(KeyError, match=missing_field):
        load_zn_map_upscaler(path, z_level=1)
