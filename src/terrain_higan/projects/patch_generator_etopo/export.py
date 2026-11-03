"""Save standalone patch generators for inference outside the training loop.

Checkpoints retain architecture and normalization; PT2 and ONNX expose noise
and target elevation inputs with dynamic batch size. Exporting a CPU copy and
checking parity before publishing protects the live model and existing files.
"""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.etopo.normalization import (
    ELEVATION_MEAN_M, ELEVATION_STD_M, denormalize_elevation, level_elevation_clip_range,
)
from terrain_higan.projects.patch_generator_etopo.models import PatchGenerator


class PatchGeneratorInferenceModule(torch.nn.Module):
    """Keep file exports patch-only while the training model also returns diagnostics."""

    def __init__(self, generator: PatchGenerator) -> None:
        super().__init__()
        self.generator = generator

    def forward(self, noise: torch.Tensor, target_elevation: torch.Tensor) -> torch.Tensor:
        patch, _, _ = self.generator(noise, target_elevation)
        return patch


def save_generator_checkpoint(generator: PatchGenerator, path: Path, *, z_level: int) -> None:
    if generator.z_level != z_level:
        raise ValueError("Patch generator checkpoint has the wrong zoom level")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 2, "z_level": z_level,
        "architecture": generator.architecture,
        "elevation_mean_m": ELEVATION_MEAN_M, "elevation_std_m": ELEVATION_STD_M,
        "state_dict": {key: value.detach().cpu().clone() for key, value in generator.state_dict().items()},
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_patch_generator(
    path: Path, *, device: torch.device | str = "cpu",
    expected_z_level: int | None = None,
) -> PatchGenerator:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 2:
        raise ValueError("Expected spatial-noise patch generator checkpoint version 2; older dense generators are incompatible")
    if expected_z_level is not None and checkpoint["z_level"] != expected_z_level:
        raise ValueError("Patch generator checkpoint has the wrong zoom level")
    if (checkpoint["elevation_mean_m"], checkpoint["elevation_std_m"]) != (ELEVATION_MEAN_M, ELEVATION_STD_M):
        raise ValueError("Patch generator elevation normalization differs from the dataset")
    # Earlier spatial-noise checkpoints called the local generator a decoder.
    architecture = dict(checkpoint["architecture"])
    state_dict = checkpoint["state_dict"]
    if "decoder_layer_specs" in architecture:
        architecture["generator_layer_specs"] = architecture.pop("decoder_layer_specs")
        state_dict = {
            name.replace("decoder_first_layer.", "generator_first_layer.", 1): value
            for name, value in state_dict.items()
        }
    model = PatchGenerator(
        z_level=checkpoint["z_level"],
        **architecture,
        patch_deviation_divisor=state_dict["patch_deviation_divisor"].item(),
    )
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def export_patch_generator(generator: PatchGenerator, output_dir: Path, *, z_level: int) -> dict[str, Path]:
    """Export a CPU copy; validate eager/PT2/ONNX parity before publishing files.

    Inputs are float32 noise [batch, 1, P+4, P+4] and target_elevation [batch, 1].
    Output elevations [batch, 1, P, P] use universal normalized units. Only the
    batch dimension varies; there is one independently trained model per level.
    """
    if generator.z_level != z_level:
        raise ValueError("Patch generator export has the wrong zoom level")
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = copy.deepcopy(generator).cpu().eval()
    export_module = PatchGeneratorInferenceModule(model).eval()
    paths = {name: output_dir / filename for name, filename in (
        ("checkpoint", "generator.pt"), ("pt2", "generator.pt2"),
        ("onnx", "generator.onnx"), ("metadata", "generator.json"),
    )}
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=output_dir) as directory:
        staging = Path(directory)
        # Use deterministic examples without consuming the training RNG.
        rng = torch.Generator().manual_seed(100)
        noise = torch.randn(2, *model.noise_shape, generator=rng)
        target = torch.tensor([[-1.0], [1.0]])
        batch = torch.export.Dim("batch", min=1)
        with torch.inference_mode():
            program = torch.export.export(
                export_module, (noise, target),
                dynamic_shapes={"noise": {0: batch}, "target_elevation": {0: batch}},
            )
            torch.export.save(program, staging / paths["pt2"].name)
            onnx_program = torch.onnx.export(
                program, args=(), input_names=["noise", "target_elevation"],
                output_names=["elevation_normalized"], dynamo=True, external_data=False,
            )
            if onnx_program is None:
                raise RuntimeError("Generator ONNX export returned no program")
            onnx_path = staging / paths["onnx"].name
            onnx_program.save(onnx_path)
            graph = onnx.load(onnx_path)
            onnx.checker.check_model(graph)
            evaluator = ReferenceEvaluator(graph)
            loaded = torch.export.load(staging / paths["pt2"].name).module()
            for count in (1, 3):
                test_noise = torch.randn(count, *model.noise_shape, generator=rng)
                test_target = torch.linspace(-2, 2, count).reshape(count, 1)
                expected, _, _ = model(test_noise, test_target)
                torch.testing.assert_close(loaded(test_noise, test_target), expected, rtol=1e-4, atol=2e-6)
                actual = torch.from_numpy(evaluator.run(None, {
                    "noise": test_noise.numpy(), "target_elevation": test_target.numpy(),
                })[0])
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
                lower, upper = level_elevation_clip_range(z_level)
                if not ((actual >= lower - 2e-6) & (actual <= upper + 2e-6)).all():
                    raise RuntimeError("Exported patch elevations exceed the zoom's output limits")
        save_generator_checkpoint(model, staging / paths["checkpoint"].name, z_level=z_level)
        metadata = {
            "format_version": 2, "model_type": "patch_generator_etopo", "z_level": z_level,
            "architecture": model.architecture,
            "patch_deviation_divisor": model.patch_deviation_divisor.item(),
            "elevation_mean_m": ELEVATION_MEAN_M, "elevation_std_m": ELEVATION_STD_M,
            "input_units": "universal_normalized_elevation",
            "inputs": {"noise": ["batch", *model.noise_shape], "target_elevation": ["batch", 1]},
            "coordinates": {"channels": ["x", "y"], "range": [-2, 2], "endpoints_included": True,
                            "branches": ["encoder", "generator"]},
            "output": {"elevation_normalized": ["batch", 1, model.patch_size, model.patch_size]},
            "output_clip_range_m": [denormalize_elevation(value) for value in level_elevation_clip_range(z_level)],
            "output_clip_range_normalized": list(level_elevation_clip_range(z_level)),
            "artifacts": {name: path.name for name, path in paths.items()},
        }
        (staging / paths["metadata"].name).write_text(json.dumps(metadata, indent=2) + "\n")
        for path in paths.values():
            (staging / path.name).replace(path)
    return paths
