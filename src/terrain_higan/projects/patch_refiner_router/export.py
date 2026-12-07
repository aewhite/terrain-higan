"""Publish and load frozen router checkpoints for upscaler training."""

from pathlib import Path

import torch

from .config import CALIBRATION_Z_LEVEL
from .models import PatchRefinerRouter


MODEL_TYPE = "patch_refiner_router"
FORMAT_VERSION = 2


def save_router(model, path, *, z_level, normalization):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    payload = {
        "model_type": MODEL_TYPE,
        "format_version": FORMAT_VERSION,
        "z_level": z_level,
        "calibration_z_level": CALIBRATION_Z_LEVEL,
        "elevation_normalization": normalization,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_router(path, *, device="cpu", expected_z_level=None, expected_normalization=None):
    """Load a frozen model returning the FABDEM weight for each normalized parent patch."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_type") != MODEL_TYPE or checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported patch refiner router checkpoint: {path}. Retrain the router for format {FORMAT_VERSION}.")
    if expected_z_level is not None and checkpoint["z_level"] != expected_z_level:
        raise ValueError(f"Expected a z{expected_z_level} router, got z{checkpoint['z_level']}")
    if expected_normalization is not None and checkpoint["elevation_normalization"] != expected_normalization:
        raise ValueError("Router elevation normalization differs from the consumer")
    state = checkpoint["state_dict"]
    with torch.random.fork_rng(devices=[]):
        model = PatchRefinerRouter(structure_vs=state["structure_vs"].item(),
                                   structure_vh=state["structure_vh"].item())
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)
