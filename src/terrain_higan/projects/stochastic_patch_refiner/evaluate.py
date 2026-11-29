"""Evaluate frozen refinement on separately supplied ETOPO shards."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from terrain_higan.etopo.dct_scaling import dct_basis
from terrain_higan.etopo.dataloader import _discover_shards, iter_raw_patch_batches
from terrain_higan.paths import DEFAULT_RUNS_DIR
from terrain_higan.models.patch_normalization import patch_std_mean
from terrain_higan.projects.stochastic_patch_refiner.export import load_generator
from terrain_higan.projects.stochastic_patch_refiner.models import expand_parent, prepare_parent


@torch.inference_mode()
def evaluate_generator(checkpoint, base_dir, *, device="cpu", sample_count=4096, batch_size=256, seed=100):
    """Use saved normalization, natural held-out frequencies, and two noise draws."""
    if sample_count <= 0 or batch_size <= 0:
        raise ValueError("sample_count and batch_size must be positive")
    model = load_generator(checkpoint, device=device)
    normalization = model.elevation_normalization
    size = model.patch_size
    shards = _discover_shards(base_dir, model.z_level, size)
    rng = torch.Generator(device=device).manual_seed(seed)
    basis = torch.tensor(dct_basis(size), dtype=torch.float32, device=device)
    power = {name: torch.zeros(size, size, dtype=torch.float64, device=device) for name in ("real", "generated")}
    residual_energy = dict(real=0., generated=0.)
    slope_energy = dict(real=0., generated=0.)
    max_parent_error, diversity_energy, count, excluded_flat_count = 0., 0., 0, 0
    for raw in iter_raw_patch_batches(shards, size, batch_size):
        real = (raw.to(device) - normalization["mean_m"]) / normalization["std_m"]
        parent = F.avg_pool2d(real, 2)
        parent_std, parent_mean = patch_std_mean(parent)
        excluded_flat_count += (parent_std == 0).sum().item()
        indices = (parent_std.flatten() > 0).nonzero(as_tuple=True)[0][:sample_count - count]
        real, parent = real[indices], parent[indices]
        take = len(real)
        if take == 0:
            continue
        prepared = prepare_parent(parent, parent_std[indices], parent_mean[indices])
        generated = model.forward_prepared(
            prepared, torch.randn(take, *model.noise_shape, generator=rng, device=device),
        )
        second = model.forward_prepared(
            prepared, torch.randn(take, *model.noise_shape, generator=rng, device=device),
        )
        diversity_energy += (generated - second).double().square().sum().item()
        max_parent_error = max(max_parent_error, (F.avg_pool2d(generated, 2) - parent).abs().max().item())
        for name, candidate in (("real", real), ("generated", generated)):
            residual = candidate - expand_parent(parent)
            residual_energy[name] += residual.double().square().sum().item()
            dx = candidate[..., :, 1:] - candidate[..., :, :-1]
            dy = candidate[..., 1:, :] - candidate[..., :-1, :]
            slope_energy[name] += dx.double().square().sum().item() + dy.double().square().sum().item()
            coefficients = basis @ residual[:, 0] @ basis.T
            power[name] += coefficients.double().square().sum(0)
        count += take
        if count == sample_count:
            break
    if count == 0:
        raise ValueError("Held-out shards contain no nonflat targets with nonflat parents")
    return dict(
        checkpoint=str(Path(checkpoint).resolve()), held_out_base_dir=str(Path(base_dir).resolve()),
        z_level=model.z_level, count=count, excluded_flat_count=excluded_flat_count, seed=seed,
        sampling="sequential_nonflat_targets_and_parents_no_augmentation",
        units="z0_normalized_elevation", elevation_normalization=normalization,
        parent_max_error=max_parent_error, diversity_rms=(diversity_energy / (count * size**2)) ** 0.5,
        residual_rms={name: (value / (count * size**2)) ** 0.5 for name, value in residual_energy.items()},
        slope_rms={name: (value / (count * 2 * size * (size - 1))) ** 0.5 for name, value in slope_energy.items()},
        residual_dct_power={name: (value / count).cpu().tolist() for name, value in power.items()},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--base-dir", type=Path, required=True, help="Separately held-out ETOPO shard root")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-count", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS_DIR / "stochastic_patch_refiner/evaluation.json")
    args = parser.parse_args(argv)
    report = evaluate_generator(args.checkpoint, args.base_dir, device=args.device,
                                sample_count=args.sample_count, batch_size=args.batch_size, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Evaluated {report['count']} held-out patches; report: {args.output}")


if __name__ == "__main__":
    main()
