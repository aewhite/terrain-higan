"""Self-contained converter checkpoints and inference loading."""
from pathlib import Path

import torch

from terrain_higan.projects.z10_patch_converter.models import PatchConverter


def save_checkpoint(path, *, model, optimizer, stats, config, target_zoom, step, device):
    payload = {
        "format_version": 1, "target_zoom": target_zoom, "step": step,
        "model_config": {"input_scale": model.input_scale.item(), "output_scale": model.output_scale.item()},
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "stats": stats, "config": config,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_converter(path, *, device="cpu"):
    """Return (model, metadata); inputs/outputs use saved global elevation units."""
    payload = torch.load(path, weights_only=True, map_location="cpu")
    model = PatchConverter(**payload["model_config"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), {
        "target_zoom": payload["target_zoom"], "step": payload["step"],
        "elevation_normalization": payload["stats"]["elevation_normalization"],
    }
