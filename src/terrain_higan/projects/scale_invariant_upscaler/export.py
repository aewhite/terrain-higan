"""Standalone patch-only checkpoints, PT2, and ONNX with dynamic batches."""
import copy
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from terrain_higan.projects.scale_invariant_upscaler.models import ScaleInvariantUpscaler

_ARTIFACT_FILENAMES = {
    "checkpoint": "generator.pt", "pt2": "generator.pt2",
    "onnx": "generator.onnx", "metadata": "generator.json",
}

# Trained float32 context layers amplify small backend rounding differences.
# Output parity uses a mixed absolute/relative budget; parent preservation and
# PT2 parity retain their separate, tighter 2e-6 absolute tolerance below.
ONNX_PARITY_ATOL = 1e-5
ONNX_PARITY_RTOL = 1e-4


def save_generator_checkpoint(generator, path: Path, *, normalization=None, training_z_levels=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(format_version=11, architecture=generator.architecture,
                   elevation_normalization=normalization, training_z_levels=training_z_levels,
                   state_dict={key: value.detach().cpu().clone() for key, value in generator.state_dict().items()})
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_generator(path: Path, *, device="cpu", expected_normalization=None) -> ScaleInvariantUpscaler:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 11:
        raise ValueError(
            f"Unsupported scale-invariant upscaler checkpoint format {checkpoint['format_version']} "
            f"in {path.resolve()}; expected format 11 for asinh-normalized inputs and losses with mean-only context. "
            "Train/export the current generator so latest points to a compatible model."
        )
    if expected_normalization is not None and checkpoint["elevation_normalization"] != expected_normalization:
        raise ValueError("Scale-invariant upscaler elevation normalization differs from z0")
    architecture = checkpoint["architecture"]
    model = ScaleInvariantUpscaler(
        z_level=architecture["z_level"],
        residual_log_scale_slope=architecture["residual_log_scale_slope"],
        residual_log_scale_intercept=architecture["residual_log_scale_intercept"],
        patch_scales=architecture["patch_scales"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def export_generator(generator, output_dir: Path, *, normalization=None, training_z_levels=None) -> dict[str, Path]:
    """Export in a fresh CPU process so BLAS/OpenMP initialize with one thread."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {kind: output_dir / name for kind, name in _ARTIFACT_FILENAMES.items()}
    with TemporaryDirectory(prefix=".export-", dir=output_dir) as directory:
        staging = Path(directory)
        checkpoint = staging / "source.pt"
        save_generator_checkpoint(generator, checkpoint, normalization=normalization, training_z_levels=training_z_levels)
        # Set these before the child imports Torch/NumPy. Changing Torch's thread
        # count after imports alone still leaves BLAS-dependent parity failures.
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        result = subprocess.run(
            [sys.executable, "-m", "terrain_higan.projects.scale_invariant_upscaler.export",
             str(checkpoint), str(staging / "artifacts")],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        (output_dir / "export.log").write_text(result.stdout)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        for path in paths.values():
            (staging / "artifacts" / path.name).replace(path)
    return paths


def _export_generator_cpu(generator, output_dir: Path, *, normalization=None, training_z_levels=None) -> dict[str, Path]:
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = copy.deepcopy(generator).cpu().eval()
    paths = {kind: output_dir / name for kind, name in _ARTIFACT_FILENAMES.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(100)
    with TemporaryDirectory(prefix=".export-", dir=output_dir) as directory, torch.inference_mode():
        staging = Path(directory)
        patches = torch.randn(2, 1, 5, 5, generator=rng)
        noise = torch.randn(2, *model.noise_shape, generator=rng)
        z_levels = torch.full((2,), model.z_level, dtype=torch.long)
        batch = torch.export.Dim("batch", min=1)
        program = torch.export.export(model, (patches, noise, z_levels),
                                      dynamic_shapes={"patches": {0: batch}, "noise": {0: batch}, "z_levels": {0: batch}})
        torch.export.save(program, staging / "generator.pt2")
        onnx_program = torch.onnx.export(program, args=(), dynamo=True, external_data=False,
                                        input_names=["patches", "noise", "z_levels"], output_names=["elevation_normalized"])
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
            calibrated_levels = sorted(model.patch_scale_by_z)
            levels = torch.tensor([calibrated_levels[i % len(calibrated_levels)] for i in range(count)])
            expected = model(inputs, test_noise, levels)
            loaded_output = loaded(inputs, test_noise, levels)
            torch.testing.assert_close(loaded_output, expected, rtol=1e-4, atol=2e-6)
            torch.testing.assert_close(torch.nn.functional.avg_pool2d(loaded_output, 2), inputs,
                                       rtol=1e-4, atol=2e-6)
            actual = torch.from_numpy(evaluator.run(None, {"patches": inputs.numpy(), "noise": test_noise.numpy(),
                                                          "z_levels": levels.numpy()})[0])
            # Trained float32 networks can differ by several ULPs across ONNX
            # convolution/reduction implementations, especially near zero.
            # Keep parent preservation tighter than the output parity budget.
            max_error = (actual - expected).abs().max().item()
            error = (actual - expected).abs()
            budget = ONNX_PARITY_ATOL + ONNX_PARITY_RTOL * expected.abs()
            budget_ratio = (error / budget).max().item()
            meter_error = (f", max_error_m={max_error * normalization['std_m']:.9g}"
                           if normalization is not None else "")
            print(f"ONNX parity batch={count}: max_abs_error={max_error:.9g}, "
                  f"rms_error={error.square().mean().sqrt().item():.9g}, "
                  f"max_budget_ratio={budget_ratio:.6g}{meter_error}; "
                  f"atol={ONNX_PARITY_ATOL}, rtol={ONNX_PARITY_RTOL}", flush=True)
            torch.testing.assert_close(actual, expected, rtol=ONNX_PARITY_RTOL, atol=ONNX_PARITY_ATOL)
            torch.testing.assert_close(torch.nn.functional.avg_pool2d(actual, 2), inputs,
                                       rtol=1e-4, atol=2e-6)
        save_generator_checkpoint(model, staging / "generator.pt", normalization=normalization, training_z_levels=training_z_levels)
        metadata = dict(
            format_version=11, model_type="scale_invariant_upscaler", architecture=model.architecture,
            elevation_normalization=normalization, input_units="z0_normalized_elevation",
            normalization_policy="asinh_fixed_per_zoom", std_correction=0, training_z_levels=training_z_levels,
            validation_cpu_threads=torch.get_num_threads(),
            validation_onnx_atol=ONNX_PARITY_ATOL, validation_onnx_rtol=ONNX_PARITY_RTOL,
            inputs={"patches": ["batch", 1, 5, 5], "noise": ["batch", *model.noise_shape], "z_levels": ["batch"]},
            context_channels=32, packed_noise_shape=["batch", 9, 5, 5],
            loss_normalization="asinh_centered_model_residuals",
            encoder_context=["mean"], critic_context=["mean"], patch_scale=model.patch_scale,
            z_levels_dtype="int64", supported_z_levels=sorted(model.patch_scale_by_z),
            coordinates={"channels": ["x", "y"], "range": [-2, 2], "shape": [1, 2, 15, 15]},
            output={"elevation_normalized": ["batch", 1, 10, 10]},
            reconstruction="nearest(input) + center_2x2(residual) / residual_divisor / patch_scale",
            residual_divisor=model.residual_divisor,
            residual_output_scale=1 / model.residual_divisor,
            residual_scale_function="exp(residual_log_scale_slope * z_level + residual_log_scale_intercept)",
            baseline_interpolation=dict(mode="nearest", scale_factor=2,
                                        mean_preservation="per_parent_cell"),
            mean_preservation="per_parent_cell", residual_std_constraint=None,
            artifacts={kind: path.name for kind, path in paths.items()},
        )
        (staging / "generator.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for path in paths.values():
            (staging / path.name).replace(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU export worker for saved scale-invariant generator weights")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(f"CPU export validation threads: {torch.get_num_threads()}", flush=True)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    _export_generator_cpu(load_generator(args.checkpoint), args.output_dir,
                          normalization=payload["elevation_normalization"], training_z_levels=payload["training_z_levels"])
