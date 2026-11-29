"""Self-contained frozen checkpoints and dynamic-batch PyTorch exports."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from terrain_higan.projects.stochastic_patch_refiner.models import PatchRefiner


FORMAT_VERSION = 7
MODEL_TYPE = "stochastic_patch_refiner"


def metadata(model, normalization):
    size, parent = model.patch_size, model.parent_size
    residual_vs, residual_vh = model.residual_vs.item(), model.residual_vh.item()
    return dict(
        format_version=FORMAT_VERSION, model_type=MODEL_TYPE, training_z_levels=[model.z_level],
        architecture=dict(z_level=model.z_level, residual_vs=residual_vs, residual_vh=residual_vh),
        elevation_normalization=normalization,
        input_units="z0_normalized_elevation", output_units="z0_normalized_elevation",
        inputs=dict(parent=["batch", 1, parent, parent], mean_context=["batch", 1],
                    noise=["batch", *model.noise_shape]),
        output=["batch", 1, size, size], noise_distribution="independent_standard_normal",
        mean_context="actual_mean_of_parent_in_z0_units",
        reconstruction="nearest(parent) + center_2x2(sinh(network_output / vs) / vh) * std(parent)",
        mean_preservation="per_parent_cell",
        patch_normalization="(parent - mean) / population_std(parent)",
        output_response="inverse calibrated SI residual asinh",
        std_correction=0, context=["mean", "log_std"], flat_parent_policy="nearest",
        noise_mapping=f"PixelShuffle(3): [B,9,{parent},{parent}] -> [B,1,{3 * parent},{3 * parent}]",
        first_layer="c256/k3", generator_layer_specs=model.generator_layer_specs,
        context_encoder_layer_specs=model.context_layer_specs,
        context_encoder_inputs=["normalized_parent", "noise"],
        context_encoder_output=["batch", 32, 1, 1],
        context_projection=dict(input_channels=34, output_channels=16, kernel_size=1),
        decoder_context_channels=16, decoder_input_channels=4,
        coordinates=dict(channels=["x", "y"], range=[-1., 1.], shape=[1, 2, 3 * parent, 3 * parent]),
    )


def save_generator(model, path, *, normalization):
    if (set(normalization) != {"mean_m", "std_m"}
            or not all(torch.isfinite(torch.tensor(value)) for value in normalization.values())
            or normalization["std_m"] <= 0):
        raise ValueError("Elevation normalization needs finite mean_m and positive std_m")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = metadata(model, normalization)
    payload["state_dict"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_generator(path, *, device="cpu", expected_normalization=None):
    """Load frozen ordinary nn.Module weights without consulting local stats."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    version = payload.get("format_version")
    if payload.get("model_type") != MODEL_TYPE or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported stochastic patch refiner checkpoint: {path}; "
                         f"expected format {FORMAT_VERSION}. Retrain with the current refiner.")
    if expected_normalization is not None and payload["elevation_normalization"] != expected_normalization:
        raise ValueError("Patch refiner elevation normalization differs from the consumer")
    # Loading a frozen resource should not perturb the consumer's noise stream.
    architecture = dict(payload["architecture"])
    with torch.random.fork_rng(devices=[]):
        model = PatchRefiner(**architecture)
    model.load_state_dict(payload["state_dict"])
    model.format_version = version
    model.elevation_normalization = payload["elevation_normalization"]
    return model.to(device).eval().requires_grad_(False)


def export_generator(model, output_dir, *, normalization):
    """Validate PT2 parity and preservation before publishing any export files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {kind: output_dir / filename for kind, filename in (
        ("checkpoint", "generator.pt"), ("pt2", "generator.pt2"), ("metadata", "generator.json"),
    )}
    cpu_model = copy.deepcopy(model).cpu().eval()
    size = cpu_model.parent_size
    rng = torch.Generator().manual_seed(100)
    with TemporaryDirectory(prefix=".export-", dir=output_dir) as directory, torch.no_grad():
        staging = Path(directory)
        parent = torch.randn(2, 1, size, size, generator=rng)
        mean = parent.mean((2, 3))
        noise = torch.randn(2, *model.noise_shape, generator=rng)
        batch = torch.export.Dim("batch", min=1)
        program = torch.export.export(
            cpu_model, (parent, mean, noise),
            dynamic_shapes={"parent": {0: batch}, "mean_context": {0: batch}, "noise": {0: batch}},
        )
        torch.export.save(program, staging / "generator.pt2")
        loaded = torch.export.load(staging / "generator.pt2").module()
        for count in (1, 3):
            test_parent = torch.randn(count, 1, size, size, generator=rng)
            test_parent[0] = 0.25 + torch.linspace(-1e-3, 1e-3, size**2).reshape(1, size, size)
            test_mean = test_parent.mean((2, 3))
            test_noise = torch.randn(count, *model.noise_shape, generator=rng)
            actual = loaded(test_parent, test_mean, test_noise)
            expected = cpu_model(test_parent, test_mean, test_noise)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
            torch.testing.assert_close(F.avg_pool2d(actual, 2), test_parent, rtol=1e-5, atol=2e-6)
        save_generator(cpu_model, staging / "generator.pt", normalization=normalization)
        document = metadata(cpu_model, normalization)
        document["artifacts"] = {kind: path.name for kind, path in paths.items()}
        (staging / "generator.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        for path in paths.values():
            (staging / path.name).replace(path)
    return paths
