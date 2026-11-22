from __future__ import annotations

import copy
import json
import math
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
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.training.response_scalars import scalar_parameters, write_scalar_cache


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
        elif layer_type is nn.PixelShuffle:
            options = {"upscale_factor": layer.upscale_factor}
        elif layer_type is nn.LeakyReLU:
            options = {"negative_slope": layer.negative_slope, "inplace": layer.inplace}
        else:
            raise ValueError(f"Cannot export upscaler layer {layer_type.__name__}")
        layers.append({"type": layer_type.__name__, "options": options})
    return layers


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
    temporary_model_path = _temporary_path(model_path)
    temporary_pt2_path = _temporary_path(pt2_path)
    temporary_onnx_path = _temporary_path(onnx_path)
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
                export_model,
                (example_input_map, example_noise),
                dynamic_shapes=dynamic_shapes,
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
        save_file(export_model.state_dict(), temporary_model_path, metadata={
            "layers": json.dumps(upscaler_layers(export_model)),
        })
        torch.export.save(exported_program, temporary_pt2_path)
        onnx_program.save(temporary_onnx_path)
        (output_dir / "dataset_stats.json").write_text(json.dumps({
            "format_version": 5, "normalization": asdict(elevation_normalization),
        }, indent=2) + "\n")
        temporary_model_path.replace(model_path)
        temporary_pt2_path.replace(pt2_path)
        temporary_onnx_path.replace(onnx_path)
    finally:
        for path in (temporary_model_path, temporary_pt2_path, temporary_onnx_path):
            _remove_if_exists(path)

    if update_latest:
        _update_latest_symlink(config.model_dir / config.level_name, output_dir)
    return model_path, pt2_path, onnx_path


def load_zn_map_upscaler(model_path: Path) -> ZnUpscalerModel:
    state_dict = load_file(model_path, device="cpu")
    with safe_open(model_path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
    layer_types = {"Conv2d": nn.Conv2d, "PixelShuffle": nn.PixelShuffle, "LeakyReLU": nn.LeakyReLU}
    layers = json.loads(metadata["layers"])
    network = nn.Sequential(*(layer_types[layer["type"]](**layer["options"]) for layer in layers))
    model = ZnUpscalerModel(network)
    model.load_state_dict(state_dict)
    return model.eval()


def upscaler_scalar_parameters(model: ZnUpscalerModel) -> dict[str, torch.nn.Parameter]:
    return {**scalar_parameters(model), "log_pixel_step": model.log_pixel_step}


def save_upscaler_scalars(model: ZnUpscalerModel, path: Path) -> None:
    write_scalar_cache(upscaler_scalar_parameters(model), path)


@torch.no_grad()
def restore_upscaler_scalars(model: ZnUpscalerModel, config: ZnUpscalerConfig) -> Path | None:
    path = config.scalar_cache_path
    parameters = upscaler_scalar_parameters(model)
    source = path if path.exists() else None
    values = json.loads(path.read_text()) if source is not None else {}
    missing = {name: name if name == "log_pixel_step" else f"output_response.{name}"
               for name in parameters if name not in values}
    if missing:
        checkpoints = sorted(path.parent.glob(f"*/{MODEL_FILENAME}"),
                         key=lambda path: path.stat().st_mtime, reverse=True)
        for checkpoint_path in checkpoints:
            with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
                if not set(missing.values()) <= set(checkpoint.keys()):
                    continue
                saved = {name: checkpoint.get_tensor(key).item() for name, key in missing.items()}
            if not all(math.isfinite(value) for value in saved.values()):
                continue
            values.update(saved)
            source = source or checkpoint_path
            break
    if not all(math.isfinite(values[name]) for name in parameters if name in values):
        raise ValueError(f"Non-finite learned scalars in {source}")
    for name, parameter in parameters.items():
        if name in values:
            parameter.fill_(values[name])
    if missing and missing.keys() <= values.keys() and not config.profile_only:
        save_upscaler_scalars(model, path)
    return source


def _update_latest_symlink(model_dir: Path, model_run_dir: Path) -> None:
    latest_path = model_dir / "latest"
    temporary_latest_path = _temporary_path(latest_path)
    relative_target = model_run_dir.relative_to(model_dir)
    try:
        temporary_latest_path.symlink_to(relative_target, target_is_directory=True)
        temporary_latest_path.replace(latest_path)
    finally:
        _remove_if_exists(temporary_latest_path)


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{uuid4().hex}{path.suffix}")


def _remove_if_exists(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
