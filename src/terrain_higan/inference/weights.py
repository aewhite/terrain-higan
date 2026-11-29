"""Loading compatible project safetensors checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .models import Upscaler, Z0Generator
from .units import ElevationNormalization


def checkpoint_path(zoom: int) -> Path:
    if zoom == 0:
        return Path("z0_generator/latest/generator.safetensors")
    name = f"z{zoom}s" if zoom > 10 else f"z{zoom}"
    return Path("zn_map_upscaler") / name / "latest/upscaler.safetensors"


def default_weights_dir() -> Path:
    module_dir = Path(__file__).resolve().parent
    packaged = module_dir / "weights"
    if packaged.is_dir():
        _verify_packaged_weights(packaged)
        return packaged
    if module_dir.parent.parent.name == "src":
        return module_dir.parents[2] / ".local" / "weights"
    raise FileNotFoundError("No packaged weights; pass weights_dir or use --weights-dir")


def _verify_packaged_weights(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format_version"] != 1 or manifest["architecture"] != "wfcai-map-inference-v1":
        raise ValueError("Unsupported packaged weights manifest")
    expected_paths = {checkpoint_path(zoom).as_posix() for zoom in range(21)}
    records = manifest["weights"]
    if len(records) != 21 or {record["path"] for record in records} != expected_paths:
        raise ValueError("Packaged weights manifest must contain exactly z0 through z10 plus z11s through z20s")
    for record in records:
        path = directory / record["path"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != record["bytes"] or digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Packaged weight checksum mismatch: {record['path']}")


def load_z0_normalization(path: Path) -> ElevationNormalization:
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        return ElevationNormalization(**json.loads(checkpoint.metadata()["normalization"]))


def load_z0(path: Path) -> Z0Generator:
    state_dict = _state_dict(path)
    model = Z0Generator(normalization=load_z0_normalization(path))
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Incompatible z0 checkpoint {path}: {error}") from error
    return model.eval()


def load_upscaler(path: Path) -> Upscaler:
    state_dict = _state_dict(path)
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
    if not metadata or "layers" not in metadata:
        raise ValueError(f"Missing upscaler layer descriptions in {path}. Re-export the checkpoint.")
    model = Upscaler(
        layers=json.loads(metadata["layers"]),
        preserve_parent_mean=json.loads(metadata.get("preserve_parent_mean", "false")),
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Incompatible upscaler checkpoint {path}: {error}") from error
    return model.eval()


def _state_dict(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(path)
    state_dict = load_file(path, device="cpu")
    if not state_dict:
        raise ValueError(f"Checkpoint {path} is empty")
    for name, value in state_dict.items():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Checkpoint {path} has invalid tensor {name}")
    return state_dict
