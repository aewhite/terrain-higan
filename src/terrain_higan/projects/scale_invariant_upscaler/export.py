"""Standalone patch-only checkpoints, PT2, and ONNX with dynamic batches."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from terrain_higan.projects.scale_invariant_upscaler.models import ScaleInvariantUpscaler


def save_generator_checkpoint(generator, path: Path, *, normalization=None, training_z_levels=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(format_version=5, architecture=generator.architecture,
                   elevation_normalization=normalization, training_z_levels=training_z_levels,
                   state_dict={key: value.detach().cpu().clone() for key, value in generator.state_dict().items()})
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_generator(path: Path, *, device="cpu") -> ScaleInvariantUpscaler:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 5:
        raise ValueError("Unsupported scale-invariant upscaler checkpoint format")
    model = ScaleInvariantUpscaler(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def export_generator(generator, output_dir: Path, *, normalization=None, training_z_levels=None) -> dict[str, Path]:
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = copy.deepcopy(generator).cpu().eval()
    paths = {kind: output_dir / name for kind, name in (
        ("checkpoint", "generator.pt"), ("pt2", "generator.pt2"),
        ("onnx", "generator.onnx"), ("metadata", "generator.json"),
    )}
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(100)
    with TemporaryDirectory(prefix=".export-", dir=output_dir) as directory, torch.inference_mode():
        staging = Path(directory)
        patches = torch.randn(2, 1, 5, 5, generator=rng)
        noise = torch.randn(2, *model.noise_shape, generator=rng)
        batch = torch.export.Dim("batch", min=1)
        program = torch.export.export(model, (patches, noise),
                                      dynamic_shapes={"patches": {0: batch}, "noise": {0: batch}})
        torch.export.save(program, staging / "generator.pt2")
        onnx_program = torch.onnx.export(program, args=(), dynamo=True, external_data=False,
                                        input_names=["patches", "noise"], output_names=["elevation_normalized"])
        if onnx_program is None:
            raise RuntimeError("Upscaler ONNX export returned no program")
        onnx_program.save(staging / "generator.onnx")
        graph = onnx.load(staging / "generator.onnx")
        onnx.checker.check_model(graph)
        evaluator = ReferenceEvaluator(graph)
        loaded = torch.export.load(staging / "generator.pt2").module()
        for count in (1, 3):
            inputs = torch.randn(count, 1, 5, 5, generator=rng)
            # Include a flat input in eager/PT2/ONNX parity checks.
            inputs[0] = 0.25
            test_noise = torch.randn(count, *model.noise_shape, generator=rng)
            expected = model(inputs, test_noise)
            torch.testing.assert_close(loaded(inputs, test_noise), expected, rtol=1e-4, atol=2e-6)
            actual = torch.from_numpy(evaluator.run(None, {"patches": inputs.numpy(), "noise": test_noise.numpy()})[0])
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
        save_generator_checkpoint(model, staging / "generator.pt", normalization=normalization, training_z_levels=training_z_levels)
        metadata = dict(
            format_version=5, model_type="scale_invariant_upscaler", architecture=model.architecture,
            elevation_normalization=normalization, input_units="z0_normalized_elevation",
            std_epsilon=1e-12, std_correction=0, training_z_levels=training_z_levels,
            inputs={"patches": ["batch", 1, 5, 5], "noise": ["batch", *model.noise_shape]},
            context_channels=32, packed_noise_shape=["batch", 9, 5, 5],
            coordinates={"channels": ["x", "y"], "range": [-2, 2], "shape": [1, 2, 15, 15]},
            output={"elevation_normalized": ["batch", 1, 10, 10]},
            reconstruction="nearest(input) + (residual - mean(residual)) * input_std",
            mean_preservation="per_patch", residual_std_constraint=None,
            artifacts={kind: path.name for kind, path in paths.items()},
        )
        (staging / "generator.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for path in paths.values():
            (staging / path.name).replace(path)
    return paths
