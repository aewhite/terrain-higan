from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from terrain_higan.dataset_stats import ElevationNormalization, load_elevation_normalization
from terrain_higan.projects.zn_map_upscaler.config import (
    MODEL_FILENAME,
    ONNX_FILENAME,
    PT2_FILENAME,
    ZnUpscalerConfig,
)
from terrain_higan.projects.zn_map_upscaler.models import FineGridUpscalerNetwork, UpscalerCalibration, ZnUpscalerModel
from terrain_higan.training.latest import update_latest_symlink
from terrain_higan.training.patch_calibration import ValueRange


def upscaler_layers(model: ZnUpscalerModel) -> list[dict]:
    """Describe the instantiated layers using PyTorch layer names and arguments."""
    layers = []
    for layer in model._network:
        layer_type = type(layer)
        if layer_type is nn.Conv2d:
            attributes = ("in_channels", "out_channels", "kernel_size", "stride", "padding",
                          "dilation", "groups", "padding_mode")
            options = {name: getattr(layer, name) for name in attributes}
            options["bias"] = layer.bias is not None
        elif layer_type is nn.LeakyReLU:
            options = {"negative_slope": layer.negative_slope, "inplace": layer.inplace}
        else:
            raise ValueError(f"Cannot export upscaler layer {layer_type.__name__}")
        layers.append({"type": layer_type.__name__, "options": options})
    return layers


def _write_upscaler_checkpoint(model: ZnUpscalerModel, path: Path, **metadata: str) -> None:
    state_dict = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    save_file(state_dict, path, metadata={
        "layers": json.dumps(upscaler_layers(model)),
        **metadata,
    })


def save_zn_map_upscaler_checkpoint(
    model: ZnUpscalerModel, path: Path, step: int, score: float,
) -> None:
    temporary_path = _temporary_path(path)
    try:
        _write_upscaler_checkpoint(model, temporary_path, step=str(step), parent_mean_mse=str(score))
        temporary_path.replace(path)
    finally:
        _remove_if_exists(temporary_path)


def save_zn_map_upscaler(
        model: ZnUpscalerModel,
        config: ZnUpscalerConfig,
        *,
        output_dir: Path | None = None,
        update_latest: bool = True,
        elevation_normalization: ElevationNormalization | None = None,
) -> tuple[Path, Path, Path]:
    if output_dir is None:
        output_dir = config.model_run_dir
    elif update_latest:
        raise ValueError("update_latest requires the configured model_run_dir")

    # The web bundle consumes the shared elevation calibration from the sidecar.
    if elevation_normalization is None:
        elevation_normalization = load_elevation_normalization()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILENAME
    pt2_path = output_dir / PT2_FILENAME
    onnx_path = output_dir / ONNX_FILENAME
    paths = (model_path, pt2_path, onnx_path)
    temporary = {path: _temporary_path(path) for path in paths}
    try:
        export_model = copy.deepcopy(model).to("cpu").eval()
        example_input_map = torch.randn(2, 1, 32, 32, dtype=torch.float32)
        example_noise = torch.randn(2, 4, 32, 32, dtype=torch.float32)
        batch = torch.export.Dim("batch", min=1)
        height = torch.export.Dim("height", min=9)
        width = torch.export.Dim("width", min=9)
        dynamic_shapes = {
            "input_map": {0: batch, 2: height, 3: width},
            "noise": {0: batch, 2: height, 3: width},
        }
        with torch.inference_mode():
            exported_program = torch.export.export(
                export_model, (example_input_map, example_noise), dynamic_shapes=dynamic_shapes,
            )
            onnx_program = torch.onnx.export(
                exported_program,
                args=(),
                input_names=["input_map", "noise"],
                output_names=["elevation_normalized"],
                dynamo=True,
                external_data=False,
            )
        if onnx_program is None:
            raise RuntimeError("ONNX export did not produce a program")
        _write_upscaler_checkpoint(export_model, temporary[model_path])
        torch.export.save(exported_program, temporary[pt2_path])
        onnx_program.save(temporary[onnx_path])
        (output_dir / "dataset_stats.json").write_text(json.dumps({
            "format_version": 5, "normalization": asdict(elevation_normalization),
        }, indent=2) + "\n")
        for path, temporary_path in temporary.items():
            temporary_path.replace(path)
    finally:
        for path in temporary.values():
            _remove_if_exists(path)

    if update_latest:
        update_latest_symlink(config.model_dir / config.level_name, output_dir)
    return model_path, pt2_path, onnx_path


def load_zn_map_upscaler(model_path: Path) -> ZnUpscalerModel:
    state_dict = load_file(model_path, device="cpu")
    with safe_open(model_path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
    layers = json.loads(metadata["layers"])
    layer_types = {"Conv2d": nn.Conv2d, "LeakyReLU": nn.LeakyReLU}
    network = FineGridUpscalerNetwork(*(layer_types[layer["type"]](**layer["options"]) for layer in layers))
    calibration = UpscalerCalibration(
        residual_vs=state_dict["output_response.vs"].item(),
        residual_vh=state_dict["output_response.vh"].item(),
        cardinal_difference_asinh_divisor=state_dict["cardinal_difference_asinh_divisor"].item(),
        residual=ValueRange(state_dict["residual_clipper.min_x"].item(), state_dict["residual_clipper.max_x"].item()),
        elevation=ValueRange(state_dict["global_clipper.min_x"].item(), state_dict["global_clipper.max_x"].item()),
    )
    model = ZnUpscalerModel(network, calibration=calibration)
    model.load_state_dict(state_dict)
    return model.eval()


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{uuid4().hex}{path.suffix}")


def _remove_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
