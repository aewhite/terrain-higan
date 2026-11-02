"""Check that saved generators preserve the live model and inference contract.

Export-marked tests exercise PT2/ONNX creation, checkpoint reconstruction,
dynamic batches, and target-mean preservation at representative zoom levels.
"""

import json

import onnx
import pytest
import torch

from terrain_higan.models.zn_training_constants import PATCH_SIZES
from terrain_higan.projects.patch_generator_etopo.export import export_patch_generator, load_patch_generator
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator

pytestmark = pytest.mark.export


@pytest.mark.parametrize("z_level", (0, 1, 3, 5, 11, 20))
def test_both_exports_dynamic_batches_and_live_model_preservation(tmp_path, z_level):
    model = PatchGenerator(patch_size=PATCH_SIZES[z_level], patch_deviation_divisor=0.1)
    # Exercise learned conditioning instead of only the initially zero modulation.
    torch.nn.init.normal_(model.encoder_first_layer.linear.weight, std=0.05)
    torch.nn.init.normal_(model.generator_first_layer.linear.weight, std=0.05)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    rng_before = torch.get_rng_state().clone()
    paths = export_patch_generator(model, tmp_path, z_level=z_level)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert all(path.stat().st_size > 0 for path in paths.values())
    assert model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert all(torch.equal(parameter.grad, torch.ones_like(parameter)) for parameter in model.parameters())
    graph = onnx.load(paths["onnx"])
    assert [item.name for item in graph.graph.input] == ["noise", "target_elevation"]
    assert graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param
    assert [dimension.dim_value for dimension in graph.graph.input[0].type.tensor_type.shape.dim[1:]] == list(model.noise_shape)
    loaded = load_patch_generator(paths["checkpoint"])
    exported = torch.export.load(paths["pt2"]).module()
    with torch.inference_mode():
        for count in (1, 5):
            noise, target = torch.randn(count, *model.noise_shape), torch.randn(count, 1)
            expected, _, _ = loaded(noise, target)
            torch.testing.assert_close(exported(noise, target), expected)
            torch.testing.assert_close(expected.mean((2, 3)), target, atol=1e-6, rtol=1e-5)
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["z_level"] == z_level
    assert metadata["architecture"]["patch_size"] == PATCH_SIZES[z_level]
    assert metadata["format_version"] == 2
    assert metadata["inputs"]["noise"] == ["batch", *model.noise_shape]
    assert metadata["coordinates"]["channels"] == ["x", "y"]
    assert not list(tmp_path.glob(".export-*"))
