"""Sample one FABDEM zoom into raw-meter terrain shards."""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import count, islice
from pathlib import Path

import numpy as np
from numba import njit

from terrain_higan.fabdem.raster import METERS_PER_SOURCE_PIXEL, NODATA, MapSampler, tile_index
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_FABDEM_BASE_DIR, DEFAULT_RUNS_DIR, configured_path


def physical_core_count():
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True))
    if sys.platform == "linux":
        topology = Path("/sys/devices/system/cpu")
        siblings = set()
        for cpu in os.sched_getaffinity(0):
            path = topology / f"cpu{cpu}/topology/thread_siblings_list"
            if path.is_file():
                siblings.add(path.read_text().strip())
            else:
                break
        else:
            if siblings:
                return len(siblings)
    raise ValueError("Could not detect physical CPU cores. Set --workers explicitly.")


def trim_map(elevation):
    valid = np.isfinite(elevation) & (elevation != NODATA)
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    if not len(rows):
        return elevation[:0, :0], valid[:0, :0]
    bounds = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return elevation[bounds], valid[bounds]


@njit
def _fill_cell_means(cells, valid, totals, partial, cell_area):
    for index in partial:
        observed = np.sort(cells[index][valid[index]])
        missing = cell_area - len(observed)
        first_gap = np.float64(observed[1]) - observed[0]
        totals[index] += (2 * np.float64(observed[0]) - first_gap) * missing
        totals[index] -= np.sum(observed[:missing], dtype=np.float64)


def pool_map(elevation, valid, factor):
    if factor == 1:
        return elevation, valid
    rows, cols = (length // factor for length in elevation.shape)
    area = factor * factor
    cells = elevation[:rows * factor, :cols * factor].reshape(rows, factor, cols, factor)
    cells = cells.transpose(0, 2, 1, 3).reshape(-1, area)
    cell_valid = valid[:rows * factor, :cols * factor].reshape(rows, factor, cols, factor)
    cell_valid = cell_valid.transpose(0, 2, 1, 3).reshape(-1, area)
    observed = cell_valid.sum(axis=1)
    eligible = observed >= area // 2
    totals = np.sum(cells, where=cell_valid, axis=1, dtype=np.float64)
    partial = np.flatnonzero(eligible & (observed < area))
    if len(partial):
        _fill_cell_means(cells, cell_valid, totals, partial, area)
    return (totals / area).astype(np.float32).reshape(rows, cols), eligible.reshape(rows, cols)


@njit
def _disjoint_origins(candidates, rows, cols, size):
    used = np.zeros((rows, cols), dtype=np.bool_)
    selected = np.empty((rows // size + 1) * (cols // size + 1), dtype=np.int64)
    total = 0
    for index in candidates:
        row, col = divmod(index, cols - size + 1)
        footprint = used[row:row + size, col:col + size]
        if not footprint.any():
            footprint[:, :] = True
            selected[total] = index
            total += 1
    return selected[:total]


def select_patches(elevation, valid, size, rng):
    rows, cols = elevation.shape
    if min(rows, cols) < size:
        return np.empty((0, size * size), dtype=np.float32)
    integral = np.zeros((rows + 1, cols + 1), dtype=np.int32)
    integral[1:, 1:] = ~valid
    np.cumsum(integral, axis=0, dtype=np.int32, out=integral)
    np.cumsum(integral, axis=1, dtype=np.int32, out=integral)
    missing = integral[size:, size:] - integral[:-size, size:]
    missing -= integral[size:, :-size]
    missing += integral[:-size, :-size]
    candidates = np.flatnonzero(missing == 0)
    rng.shuffle(candidates)
    selected = _disjoint_origins(candidates, rows, cols, size)
    row, col = np.divmod(selected, cols - size + 1)
    offsets = np.arange(size)
    return elevation[row[:, None, None] + offsets[:, None],
                     col[:, None, None] + offsets].reshape(len(selected), size * size)


class PatchSampler:
    def __init__(self, tiles, map_size, patch_size, zoom, seed):
        self.maps = MapSampler(tiles, map_size)
        self.patch_size = patch_size
        self.factor = 2 ** (14 - zoom)
        self.seed = seed

    def sample(self, index):
        rng = np.random.default_rng([self.seed, index, 0])
        elevation, valid = trim_map(self.maps.random_map(rng))
        preview = None
        if elevation.size and (index == 0 or (index + 1) % 100 == 0):
            stride = (max(elevation.shape) + 255) // 256
            preview = elevation[::stride, ::stride].copy()
        elevation, valid = pool_map(elevation, valid, self.factor)
        return select_patches(elevation, valid, self.patch_size, rng), preview


_worker_sampler = None


def _init_worker(sampler):
    global _worker_sampler
    _worker_sampler = sampler


def _sample_map(index):
    return _worker_sampler.sample(index)


def map_batches(sampler, workers, prefetch_factor):
    indices = count()
    if workers == 0:
        yield from map(sampler.sample, indices)
        return

    executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_worker, initargs=(sampler,))
    try:
        pending = deque(executor.submit(_sample_map, index)
                        for index in islice(indices, workers * prefetch_factor))
        while True:
            yield pending.popleft().result()
            pending.append(executor.submit(_sample_map, next(indices)))
    finally:
        executor.shutdown(cancel_futures=True)


def shuffled_batches(maps, size, target, buffer_size, rng):
    buffer = np.empty((min(buffer_size, target), size * size), dtype=np.float32)
    buffered = 0
    accepted = 0
    empty_maps = 0
    for map_count, patches in enumerate(maps, 1):
        empty_maps = 0 if len(patches) else empty_maps + 1
        if empty_maps >= 256:
            raise ValueError("No valid patches in 256 consecutive maps. Check the source and sample sizes.")
        patches = patches[:target - accepted]
        accepted += len(patches)
        fill = min(len(buffer) - buffered, len(patches))
        buffer[buffered:buffered + fill] = patches[:fill]
        buffered += fill
        for start in range(fill, len(patches), min(len(buffer), 4096)):
            incoming = patches[start:start + min(len(buffer), 4096)]
            slots = rng.choice(len(buffer), len(incoming), replace=False)
            yield buffer[slots]
            buffer[slots] = incoming
        if map_count % 100 == 0 or accepted == target:
            print(f"{map_count:,} maps, {accepted:,}/{target:,} patches accepted", flush=True)
        if accepted == target:
            break
    if accepted != target:
        raise ValueError(f"Map stream ended at {accepted:,} of {target:,} patches")
    order = rng.permutation(buffered)
    for start in range(0, buffered, 4096):
        yield buffer[order[start:start + 4096]]


def _log_maps(maps, writer, patch_size, target):
    from torch import from_numpy

    from terrain_higan.visualization import elevation_to_terrain_rgb

    accepted = 0
    for step, (patches, preview) in enumerate(maps, 1):
        accepted = min(target, accepted + len(patches))
        if step == 1 or step % 100 == 0 or accepted == target:
            writer.add_scalar("sampling/accepted_patches", accepted, step)
            writer.add_scalar("sampling/patches_per_map", len(patches), step)
            if preview is not None:
                terrain = from_numpy(preview)
                invalid = from_numpy(~np.isfinite(preview) | (preview == NODATA))
                rgb = elevation_to_terrain_rgb(terrain.masked_fill(invalid, 0))
                rgb[:, invalid] = 0
                writer.add_image("previews/map", rgb, step)
            if len(patches):
                patch = from_numpy(patches[0].reshape(patch_size, patch_size))
                writer.add_image("previews/patch", elevation_to_terrain_rgb(patch), step)
        yield patches


def _parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z-level", type=int, choices=range(11, 15), required=True)
    parser.add_argument("--patch-size", type=int, default=10)
    parser.add_argument("--target-patches", type=int, default=30_000_000)
    parser.add_argument("--map-size", type=int, default=2048)
    parser.add_argument("--shuffle-buffer-size", type=int, default=262_144)
    parser.add_argument("--source-dir", type=Path,
                        default=configured_path("FABDEM_SOURCE_DIR", DEFAULT_DATA_DIR / "fabdem_v12"))
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_FABDEM_BASE_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR / "fabdem_patches",
                        help="Root directory for TensorBoard logs")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, help="Defaults to available physical CPU cores. Use 0 to run inline.")
    parser.add_argument("--prefetch-factor", type=int, default=2)
    args = parser.parse_args(argv)
    if args.workers is None:
        try:
            args.workers = physical_core_count()
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
    if min(args.patch_size, args.target_patches, args.shuffle_buffer_size, args.prefetch_factor) <= 0:
        parser.error("Patch size, target count, shuffle buffer size, and prefetch factor must be positive")
    if args.workers < 0 or (args.seed is not None and args.seed < 0):
        parser.error("Worker count and seed must be nonnegative")
    if args.map_size < args.patch_size * 2 ** (14 - args.z_level):
        parser.error("Map size must fit at least one complete patch at the requested zoom")
    return args


def main(argv=None):
    from torch import from_numpy
    from torch.utils.tensorboard import SummaryWriter

    from terrain_higan.etopo.process_etopo import ShardManager

    args = _parse_arguments(argv)
    relative = Path(f"z{args.z_level}") / f"{args.patch_size}x{args.patch_size}"
    output = args.base_dir / relative
    if output.exists():
        raise FileExistsError(f"Dataset already exists: {output}")
    tiles = tile_index(args.source_dir)
    seed = args.seed if args.seed is not None else np.random.SeedSequence().entropy
    sampler = PatchSampler(tiles, args.map_size, args.patch_size, args.z_level, seed)
    shuffle_rng = np.random.default_rng([seed, 0, 1])
    log_dir = args.runs_dir / f"z{args.z_level}" / str(time.time_ns())
    print(f"Sampling z{args.z_level} with {args.workers} workers and seed {seed}", flush=True)
    print(f"TensorBoard logs: {log_dir}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fabdem-", dir=output.parent) as temporary:
        staging = Path(temporary)
        writer = ShardManager(staging)
        with SummaryWriter(log_dir=str(log_dir)) as summary, closing(
            map_batches(sampler, args.workers, args.prefetch_factor)
        ) as maps:
            try:
                logged_maps = _log_maps(maps, summary, args.patch_size, args.target_patches)
                for batch in shuffled_batches(logged_maps, args.patch_size, args.target_patches,
                                              args.shuffle_buffer_size, shuffle_rng):
                    writer.write_sample(args.z_level, from_numpy(batch))
            finally:
                writer.close_all()
        metadata = vars(args) | {"seed": seed, "tensorboard_log_dir": log_dir.resolve(),
                                 "source_meters_per_pixel": METERS_PER_SOURCE_PIXEL,
                                 "output_meters_per_pixel": sampler.factor * METERS_PER_SOURCE_PIXEL}
        (staging / relative / "sampling.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
        (staging / relative).rename(output)
    print(f"Wrote {args.target_patches:,} patches to {output}", flush=True)


if __name__ == "__main__":
    main()
