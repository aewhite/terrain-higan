import unittest
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import pytest
import torch
from safetensors import safe_open
from onnx.reference import ReferenceEvaluator
from safetensors.torch import load_file

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.inference.weights import load_upscaler
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import load_zn_map_upscaler, save_zn_map_upscaler, upscaler_layers


pytestmark = pytest.mark.export


class ZnUpscalerExportTest(unittest.TestCase):
    def test_export_preserves_artifacts_interfaces_and_live_model(self) -> None:
        for z_level, layer_specs in (
            (1, ZnUpscalerConfig().model_layer_specs),
            (11, "c8/k3/d2 c4/k5 c3/k5 c1/k3"),
        ):
            with self.subTest(z_level=z_level), TemporaryDirectory() as directory:
                config = ZnUpscalerConfig(z_level=z_level, model_dir=Path(directory))
                model = ZnUpscalerModel(layer_specs=layer_specs, calibration=TEST_UPSCALER_CALIBRATION)
                with torch.no_grad():
                    model.cardinal_difference_asinh_divisor.fill_(0.2)
                    model.residual_clipper.min_x.fill_(-0.1)
                    model.residual_clipper.max_x.fill_(0.1)
                    model.global_clipper.min_x.fill_(-0.05)
                    model.global_clipper.max_x.fill_(0.05)
                    model.output_response.vs.fill_(0.7)
                    model.output_response.vh.fill_(2.5)
                    if z_level == 11:
                        model._network[-1].bias.fill_(1000.0)
                for parameter in model.parameters():
                    parameter.grad = torch.full_like(parameter, 0.01)
                original = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
                gradients = [parameter.grad.clone() for parameter in model.parameters()]
                paths = save_zn_map_upscaler(model, config)
                self.assertEqual(paths, (config.model_path, config.pt2_path, config.onnx_path))
                self.assertEqual([path.name for path in paths], ["upscaler.safetensors", "upscaler.pt2", "upscaler.onnx"])
                self.assertTrue(all(path.stat().st_size for path in paths))
                self.assertEqual((config.model_dir / config.level_name / "latest").readlink(), Path(config.run_dir.name))
                sidecar = config.model_run_dir / "dataset_stats.json"
                self.assertEqual(set(config.model_run_dir.iterdir()), set(paths) | {sidecar})
                self.assertEqual(json.loads(sidecar.read_text())["normalization"], asdict(load_elevation_normalization()))
                self.assertTrue(model.training)
                for name, tensor in model.state_dict().items():
                    torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)
                for parameter, gradient in zip(model.parameters(), gradients):
                    self.assertEqual(parameter.device.type, "cpu")
                    torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
                saved = load_file(paths[0])
                with safe_open(paths[0], framework="pt", device="cpu") as checkpoint:
                    metadata = checkpoint.metadata()
                    self.assertNotIn("layer_specs", metadata)
                    layers = json.loads(metadata["layers"])
                    convolutions = [layer["options"] for layer in layers if layer["type"] == "Conv2d"]
                    self.assertEqual(len(convolutions), len(layer_specs.split()))
                    self.assertEqual(convolutions[0]["in_channels"], 6)
                    self.assertEqual(convolutions[-1]["in_channels"], convolutions[-2]["out_channels"] + 6)
                    self.assertIn([2, 2], [layer["dilation"] for layer in convolutions])
                    self.assertNotIn("baseline_mode", checkpoint.metadata())
                    self.assertNotIn("normalization", checkpoint.metadata())
                self.assertEqual(saved.keys(), original.keys())
                for name, tensor in saved.items():
                    torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)
                loaded = load_zn_map_upscaler(paths[0])
                portable = load_upscaler(paths[0])
                self.assertEqual(upscaler_layers(loaded), upscaler_layers(model))
                torch.testing.assert_close(loaded.cardinal_difference_asinh_divisor, model.cardinal_difference_asinh_divisor)
                self.assertFalse(loaded.training)
                exported = torch.export.load(paths[1]).module()
                graph = onnx.load(paths[2])
                onnx.checker.check_model(graph)
                difference_weights = {value.name for value in graph.graph.initializer if tuple(value.dims) == (4, 1, 3, 3)}
                self.assertTrue(any(node.op_type == "Conv" and node.input[1] in difference_weights
                                    for node in graph.graph.node))
                self.assertEqual([value.name for value in graph.graph.input], ["input_map", "noise"])
                self.assertEqual([value.name for value in graph.graph.output], ["elevation_normalized"])
                for first, second in zip(graph.graph.input[0].type.tensor_type.shape.dim, graph.graph.input[1].type.tensor_type.shape.dim):
                    if first.dim_param:
                        self.assertEqual(first.dim_param, second.dim_param)
                evaluator = ReferenceEvaluator(graph)
                for shape in ((1, 1, 9, 11), (3, 1, 12, 15)):
                    input_map = torch.randn(shape) * 0.01
                    if shape[0] > 1:
                        input_map[1].fill_(-0.1)
                        input_map[2].fill_(0.1)
                    noise = torch.randn(shape[0], 4, shape[2], shape[3])
                    with torch.inference_mode():
                        expected = loaded(input_map, noise)
                        pt2_output = exported(input_map, noise)
                        torch.testing.assert_close(pt2_output, expected)
                        torch.testing.assert_close(portable(input_map, noise), expected)
                        training = model(input_map, noise)
                        torch.testing.assert_close(training[:, -1:], expected, rtol=0, atol=0)
                    actual = evaluator.run(None, {"input_map": input_map.numpy(), "noise": noise.numpy()})[0]
                    np.testing.assert_allclose(actual, pt2_output.numpy(), rtol=1e-4, atol=1e-6)
