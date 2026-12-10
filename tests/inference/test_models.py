from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import torch
import pytest
from safetensors.torch import save_file

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.inference.models import Upscaler, Z0Generator
from terrain_higan.inference.weights import load_upscaler
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import upscaler_layers


@pytest.mark.parametrize(("module", "unwanted_package"), [
    ("terrain_higan.inference.models", "terrain_higan.projects"),
    ("terrain_higan.projects.zn_map_upscaler.models", "terrain_higan.inference"),
])
def test_upscaler_model_modules_import_independently(module, unwanted_package):
    source_root = Path(__file__).resolve().parents[2] / "src"
    subprocess.run([sys.executable, "-c", """
import importlib
import sys

sys.path.insert(0, sys.argv[1])
importlib.import_module(sys.argv[2])
unwanted = sys.argv[3]
dependencies = [name for name in sys.modules if name == unwanted or name.startswith(unwanted + ".")]
assert not dependencies, dependencies
""", str(source_root), module, unwanted_package], check=True)


def test_z0_generator_uses_current_checkpoint_layout() -> None:
    model = Z0Generator()
    assert tuple(model(torch.randn(2, 1, 32, 33)).shape) == (2, 1, 16, 17)
    assert "network.0.weight" in model.state_dict()
    assert "network.12.weight" in model.state_dict()


def test_inference_upscaler_returns_elevation_only() -> None:
    training_model = ZnUpscalerModel("c8/k5 c8/k3/d2 c8/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
    model = Upscaler(layers=upscaler_layers(training_model))
    output = model(torch.randn(2, 1, 16, 17), torch.randn(2, 4, 16, 17))

    assert isinstance(output, torch.Tensor)
    assert tuple(output.shape) == (2, 1, 16, 18)


@pytest.mark.parametrize("layer_specs", [
    "c8/k5 c4/k3/d2 c2/k5 c1/k3",
    "c8/k5 c4/k3/d2 c3/k5 c1/k3",
])
def test_inference_loader_preserves_current_checkpoint(tmp_path, layer_specs) -> None:
    training_model = ZnUpscalerModel(layer_specs=layer_specs, calibration=TEST_UPSCALER_CALIBRATION).eval()
    path = tmp_path / "upscaler.safetensors"
    save_file(training_model.state_dict(), path, metadata={
        "layers": json.dumps(upscaler_layers(training_model)),
    })

    loaded = load_upscaler(path)
    torch.testing.assert_close(loaded.cardinal_difference_asinh_divisor, training_model.cardinal_difference_asinh_divisor)

    input_map = torch.randn(2, 1, 13, 15) * 0.01
    noise = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(
        loaded(input_map, noise), training_model(input_map, noise),
        rtol=0, atol=1e-6,
    )


def test_inference_loader_uses_complete_layer_metadata(tmp_path) -> None:
    # Swap the first two kernels to verify the loader follows the checkpoint's layer order.
    layer_specs = "c8/k3/d2 c4/k5 c3/k5 c1/k3"
    training = ZnUpscalerModel(layer_specs=layer_specs, calibration=TEST_UPSCALER_CALIBRATION).eval()
    with torch.no_grad():
        training.cardinal_difference_asinh_divisor.fill_(0.2)
        training.residual_clipper.min_x.fill_(-0.1)
        training.residual_clipper.max_x.fill_(0.1)
        training.global_clipper.min_x.fill_(-0.05)
        training.global_clipper.max_x.fill_(0.05)
        training.output_response.vs.fill_(0.7)
        training.output_response.vh.fill_(2.5)
    path = tmp_path / "upscaler.safetensors"
    save_file(training.state_dict(), path, metadata={
        "layers": json.dumps(upscaler_layers(training)),
    })
    loaded = load_upscaler(path)
    torch.testing.assert_close(loaded.cardinal_difference_asinh_divisor, training.cardinal_difference_asinh_divisor)
    assert isinstance(training._network[-1], torch.nn.Conv2d)
    assert training._network[-1].out_channels == 1
    parents = torch.randn(2, 1, 13, 15) * 0.01
    noise = torch.randn(2, 4, 13, 15)
    torch.testing.assert_close(loaded(parents, noise), training(parents, noise), rtol=0, atol=1e-6)


def test_inference_upscaler_matches_training_model() -> None:
    training_model = ZnUpscalerModel(layer_specs="c8/k5 c8/k3/d2 c8/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION).eval()
    inference_model = Upscaler(layers=upscaler_layers(training_model)).eval()
    inference_model.load_state_dict(training_model.state_dict())
    input_map = torch.randn(1, 1, 16, 17)
    noise = torch.randn(1, 4, 16, 17)

    with torch.inference_mode():
        expected = training_model(input_map, noise)
        actual = inference_model(input_map, noise)

    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("upscaler_normalization", [None, {"mean_m": 10, "std_m": 100}])
def test_weight_chain_uses_z0_calibration(tmp_path, monkeypatch, upscaler_normalization):
    from terrain_higan import dataset_stats
    from terrain_higan.inference import TerrainWorld
    from terrain_higan.projects.z0_generator.models import Z0Generator as TrainingZ0

    z0 = TrainingZ0()
    upscaler = ZnUpscalerModel(layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
    base_path, upscaler_path = tmp_path / "base.safetensors", tmp_path / "upscaler.safetensors"
    save_file(z0.state_dict(), base_path, metadata={
        "stats": json.dumps(asdict(z0.stats)), "normalization": json.dumps(asdict(z0.normalization)),
    })
    upscaler_metadata = {
        "layers": json.dumps(upscaler_layers(upscaler)),
    }
    if upscaler_normalization is not None:
        upscaler_metadata["normalization"] = json.dumps(upscaler_normalization)
    save_file(upscaler.state_dict(), upscaler_path, metadata=upscaler_metadata)
    monkeypatch.setattr(dataset_stats, "DEFAULT_STATS_DIR", tmp_path / "no-datasets")
    dataset_stats.load_dataset_stats.cache_clear()
    world = TerrainWorld.from_weights(seed=1, z0_path=base_path, upscaler_paths={1: upscaler_path})
    assert asdict(world.elevation_normalization()) == asdict(z0.normalization)
