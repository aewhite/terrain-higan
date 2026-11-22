"""Materialize a trained high-zoom generator into a separate predecessor-map pool."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from terrain_higan.etopo.sampling import PatchMeanSampler
from terrain_higan.projects.high_zoom_patch_generator.export import load_generator, file_sha256
from terrain_higan.paths import DEFAULT_DATA_DIR


@torch.inference_mode()
def generate_maps(checkpoint, output_dir, *, total_samples=1024, map_size=32, batch_size=128,
                  file_batch_size=8192, device="cpu", seed=100):
    if min(total_samples, batch_size, file_batch_size) <= 0 or map_size < 10:
        raise ValueError("Need positive sample/batch counts and map_size >= 10")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Map output directory must be empty: {output_dir}")
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = load_generator(checkpoint, device=device)
    sampler = PatchMeanSampler(payload["mean_pdf"].to(device))
    selected = torch.device(device)
    # Isolate materialization's random stream from callers using this as a helper.
    devices = [selected] if selected.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if selected.type == "cuda":
            with torch.cuda.device(selected):
                torch.cuda.manual_seed(seed)
        completed, file_index = 0, 0
        while completed < total_samples:
            in_file = min(file_batch_size, total_samples - completed)
            batches = []
            for start in range(0, in_file, batch_size):
                count = min(batch_size, in_file - start)
                noise = torch.randn(count, 1, map_size + 16, map_size + 16, device=device)
                batches.append(model(noise, sampler.sample(count)).cpu().numpy())
            np.save(output_dir / f"maps_{file_index:06d}.npy", np.concatenate(batches))
            completed += in_file
            file_index += 1
    metadata = dict(z_level=model.z_level, elevation_normalization=model.elevation_normalization,
                    generator_checkpoint=str(Path(checkpoint).resolve()), generator_sha256=file_sha256(checkpoint),
                    map_size=map_size, sample_count=total_samples, seed=seed,
                    batch_size=batch_size, file_batch_size=file_batch_size,
                    mean_sampling="saved_predecessor_mean_pdf", units="z0_normalized_elevation")
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--total-samples", type=int, default=1024)
    parser.add_argument("--map-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--file-batch-size", type=int, default=8192)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args(argv)
    output_dir = args.output_dir
    if output_dir is None:
        payload = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        output_dir = DEFAULT_DATA_DIR / "high_zoom_patch_generator/maps" / f"z{payload['z_level']}"
    return generate_maps(args.checkpoint, output_dir, total_samples=args.total_samples, map_size=args.map_size,
                         batch_size=args.batch_size, file_batch_size=args.file_batch_size, device=args.device, seed=args.seed)


if __name__ == "__main__":
    main()
