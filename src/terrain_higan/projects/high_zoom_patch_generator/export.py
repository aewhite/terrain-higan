"""Versioned standalone weights and dynamic spatial/batch PT2 exports."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.projects.high_zoom_patch_generator.models import HighZoomGenerator, HALO


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata(model, *, z_level, normalization):
    return dict(format_version=3, model_type="high_zoom_patch_generator", z_level=z_level,
                architecture=model.architecture, elevation_normalization=normalization,
                input_units="z0_normalized_elevation", output_units="z0_normalized_elevation",
                halo=HALO, receptive_field=17, mean_policy="soft_conditioning_with_training_mean_loss",
                inputs=dict(noise=["batch", 1, "height+16", "width+16"], mean_context=["batch", 1]),
                output=["batch", 1, "height", "width"], minimum_noise_size=26,
                training_geometry=dict(noise_size=34, map_size=18, crop_size=10),
                reconstruction="mean_context + exp(output_scale) * sinh(network_output * exp(sinh_scale))",
                output_scale_policy="learned_log_scales_inside_and_outside_sinh",
                raw_std_target=1.0, deviation_mean_target=0.0)


def save_generator(model, path, *, z_level, normalization, calibration, provenance):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = metadata(model, z_level=z_level, normalization=normalization)
    payload.update(state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()},
                   mean_pdf=calibration["mean_pdf"].cpu(), provenance=provenance)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_generator(path, *, device="cpu", expected_normalization=None):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("format_version") != 3 or payload.get("model_type") != "high_zoom_patch_generator":
        raise ValueError(f"Unsupported high-zoom generator checkpoint: {path}")
    if expected_normalization is not None and payload["elevation_normalization"] != expected_normalization:
        raise ValueError("High-zoom elevation normalization differs from the consumer")
    with torch.random.fork_rng(devices=[]):
        model = HighZoomGenerator(**payload["architecture"])
    model.load_state_dict(payload["state_dict"])
    model.elevation_normalization = payload["elevation_normalization"]
    model.z_level = payload["z_level"]
    return model.to(device).eval().requires_grad_(False)


def export_generator(model, directory, *, z_level, normalization, calibration, provenance):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {kind: directory / name for kind, name in (
        ("checkpoint", "generator.pt"), ("pt2", "generator.pt2"), ("metadata", "generator.json"))}
    cpu = copy.deepcopy(model).cpu().eval()
    rng = torch.Generator().manual_seed(100)
    with TemporaryDirectory(prefix=".export-", dir=directory) as temporary, torch.no_grad():
        staging = Path(temporary)
        noise = torch.randn(2, 1, 34, 34, generator=rng)
        mean = torch.randn(2, 1, generator=rng)
        batch = torch.export.Dim("batch", min=1)
        height, width = torch.export.Dim("height", min=26), torch.export.Dim("width", min=26)
        program = torch.export.export(cpu, (noise, mean), dynamic_shapes={
            "noise": {0: batch, 2: height, 3: width}, "mean_context": {0: batch}})
        torch.export.save(program, staging / "generator.pt2")
        loaded = torch.export.load(staging / "generator.pt2").module()
        for count, h, w in ((1, 26, 28), (3, 40, 42)):
            test_noise = torch.randn(count, 1, h, w, generator=rng)
            test_mean = torch.randn(count, 1, generator=rng)
            torch.testing.assert_close(loaded(test_noise, test_mean), cpu(test_noise, test_mean), rtol=1e-4, atol=2e-6)
        save_generator(cpu, staging / "generator.pt", z_level=z_level, normalization=normalization,
                       calibration=calibration, provenance=provenance)
        document = metadata(cpu, z_level=z_level, normalization=normalization)
        document.update(provenance=provenance, artifacts={kind: path.name for kind, path in paths.items()})
        (staging / "generator.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        for path in paths.values():
            (staging / path.name).replace(path)
    return paths
