"""Sample shared FABDEM windows into shuffled z11–z14 terrain shards."""

import argparse
import fcntl
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from array import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path

import numpy as np
from numba import njit

from terrain_higan.fabdem.raster import METERS_PER_SOURCE_PIXEL, NODATA, MapSampler, tile_index
from terrain_higan.paths import DEFAULT_DATA_DIR, DEFAULT_FABDEM_BASE_DIR, DEFAULT_RUNS_DIR, configured_path

ZOOMS = range(11, 15)
MEAN_ELEVATION_BAND_M = 100
NODATA_REPAIR_BELOW_M = 50
FLOAT_BYTES = np.dtype(np.float32).itemsize
SHARD_BYTES = 10 * 1024**2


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


def _patch_contains(mask, size):
    rows, cols = mask.shape
    integral = np.zeros((rows + 1, cols + 1), dtype=np.int32)
    integral[1:, 1:] = mask
    np.cumsum(integral, axis=0, dtype=np.int32, out=integral)
    np.cumsum(integral, axis=1, dtype=np.int32, out=integral)
    counts = integral[size:, size:] - integral[:-size, size:]
    counts -= integral[size:, :-size]
    counts += integral[:-size, :-size]
    return counts > 0


def _select_patch_cells(eligible_origins, rows, cols, size, rng):
    candidates = np.flatnonzero(eligible_origins)
    rng.shuffle(candidates)
    selected = _disjoint_origins(candidates, rows, cols, size)
    row, col = np.divmod(selected, cols - size + 1)
    offsets = np.arange(size)
    return row[:, None, None] + offsets[:, None], col[:, None, None] + offsets


def select_patches(elevation, valid, size, rng, *, factor=1):
    rows, cols = (length // factor for length in elevation.shape)
    if min(rows, cols) < size:
        return np.empty((0, size * size), dtype=np.float32)
    if factor == 1:
        row, col = _select_patch_cells(~_patch_contains(~valid, size), rows, cols, size, rng)
        return elevation[row, col].reshape(-1, size * size)

    area = factor * factor
    cells = elevation[:rows * factor, :cols * factor].reshape(rows, factor, cols, factor)
    cells = cells.transpose(0, 2, 1, 3).reshape(-1, area)
    cell_valid = valid[:rows * factor, :cols * factor].reshape(rows, factor, cols, factor)
    cell_valid = cell_valid.transpose(0, 2, 1, 3).reshape(-1, area)
    observed = cell_valid.sum(axis=1)
    eligible = observed >= area // 2
    totals = np.sum(cells, where=cell_valid, axis=1, dtype=np.float64)
    partial = eligible & (observed < area)
    origins = ~_patch_contains(~eligible.reshape(rows, cols), size)
    if partial.any():
        # Compare each cell's observed mean before repairing any missing values.
        low = eligible & (totals < NODATA_REPAIR_BELOW_M * observed)
        needs_repair = _patch_contains(partial.reshape(rows, cols), size)
        has_low_cell = _patch_contains(low.reshape(rows, cols), size)
        origins &= ~needs_repair | has_low_cell

    row, col = _select_patch_cells(origins, rows, cols, size, rng)
    selected = (row * cols + col).reshape(-1, size * size)
    repair = selected[partial[selected]]
    if len(repair):
        _fill_cell_means(cells, cell_valid, totals, repair, area)
    return (totals[selected] / area).astype(np.float32)


class PatchSampler:
    def __init__(self, tiles, map_size, patch_size, seed):
        self.maps = MapSampler(tiles, map_size)
        self.patch_size = patch_size
        self.seed = seed

    def sample(self, index):
        rng = np.random.default_rng([self.seed, index, 0])
        elevation, valid = trim_map(self.maps.random_map(rng))
        preview = None
        if elevation.size and (index == 0 or (index + 1) % 100 == 0):
            stride = (max(elevation.shape) + 255) // 256
            preview = elevation[::stride, ::stride].copy()
        patches = []
        for zoom in ZOOMS:
            patch_rng = np.random.default_rng([self.seed, index, zoom])
            patches.append(select_patches(elevation, valid, self.patch_size, patch_rng, factor=2 ** (14 - zoom)))
        return patches, preview


_worker_sampler = None


def _init_worker(sampler):
    global _worker_sampler
    _worker_sampler = sampler


def _sample_map(index):
    return _worker_sampler.sample(index)


def map_batches(sampler, windows, workers, prefetch_factor):
    indices = iter(windows)
    if workers == 0:
        yield from map(sampler.sample, indices)
        return

    executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_worker, initargs=(sampler,))
    try:
        pending = deque(executor.submit(_sample_map, index)
                        for index in islice(indices, workers * prefetch_factor))
        while pending:
            yield pending.popleft().result()
            index = next(indices, None)
            if index is not None:
                pending.append(executor.submit(_sample_map, index))
    finally:
        executor.shutdown(cancel_futures=True)


class BandSample:
    """A uniform sample of one elevation band's candidates in the shared buffer."""

    def __init__(self):
        self.slots = array("q")
        self.seen = 0

    def release(self, quota, rng):
        slots = np.frombuffer(self.slots, dtype=np.int64)
        removed = rng.choice(len(slots), len(slots) - quota, replace=False, shuffle=False)
        released = slots[removed]
        from_tail = removed >= quota
        keep_tail = np.ones(len(slots) - quota, dtype=bool)
        keep_tail[removed[from_tail] - quota] = False
        slots[removed[~from_tail]] = slots[quota:][keep_tail]
        del slots
        del self.slots[quota:]
        return released

    def add(self, buffer, patches, rows, new_slots, rng):
        if len(new_slots):
            # A quota can grow only while it can still hold every earlier candidate.
            buffer[new_slots] = patches[rows[:len(new_slots)]]
            self.slots.frombytes(new_slots.tobytes())
        previous = self.seen + len(new_slots)
        incoming = rows[len(new_slots):]
        self.seen += len(rows)
        if len(incoming) and self.slots:
            # Algorithm R, keeping the last arrival when slot draws collide.
            choices = rng.integers(previous + np.arange(1, len(incoming) + 1))
            accepted = np.flatnonzero(choices < len(self.slots))[::-1]
            slots, offsets = np.unique(choices[accepted], return_index=True)
            destinations = np.frombuffer(self.slots, dtype=np.int64)[slots]
            buffer[destinations] = patches[incoming[accepted[offsets]]]


def _balanced_quotas(counts, capacity):
    """Divide capacity equally among bands that have enough candidates."""
    for bands_left, count in zip(range(len(counts), 0, -1), sorted(counts)):
        quota, extra = divmod(capacity, bands_left)
        if count > quota:
            break
        capacity -= count
    else:
        return counts

    quotas = [min(count, quota) for count in counts]
    # Insertion order resolves one-slot ties. An already saturated band's
    # quota can then only stay the same or shrink as more candidates arrive.
    for index in (index for index, count in enumerate(counts) if count > quota):
        if not extra:
            break
        quotas[index] += 1
        extra -= 1
    return quotas


def _extend_elevation_extrema(extrema, band, minimum, maximum):
    old_min, old_max = extrema.get(band, (math.inf, -math.inf))
    extrema[band] = min(old_min, minimum), max(old_max, maximum)


class ElevationBandReservoir:
    """Balance each chunk across its observed patch-mean elevation bands."""

    def __init__(self, capacity, patch_size, rng):
        self.capacity = capacity
        self.patches = np.empty((capacity, patch_size**2), dtype=np.float32)
        self.rng = rng
        self.bands = {}
        self.extrema = {}
        self.seen = 0

    def add(self, patches):
        if not len(patches):
            return
        means = patches.mean(axis=1, dtype=np.float64)
        bands = np.floor(means / MEAN_ELEVATION_BAND_M).astype(np.int64) * MEAN_ELEVATION_BAND_M
        order = np.argsort(bands, kind="stable")
        ordered_bands = bands[order]
        breaks = np.flatnonzero(ordered_bands[1:] != ordered_bands[:-1]) + 1
        starts = np.r_[0, breaks]
        stops = np.r_[breaks, len(order)]
        minima, maxima = patches.min(axis=1), patches.max(axis=1)
        arrivals = {}
        for band, start, stop in zip(ordered_bands[starts], starts, stops):
            band = int(band)
            rows = arrivals[band] = order[start:stop]
            if band not in self.bands:
                self.bands[band] = BandSample()
            _extend_elevation_extrema(self.extrema, band, float(minima[rows].min()), float(maxima[rows].max()))

        counts = [sample.seen + len(arrivals.get(band, ())) for band, sample in self.bands.items()]
        quotas = _balanced_quotas(counts, self.capacity)
        previous_count = min(self.seen, self.capacity)
        self.seen += len(patches)
        free = [np.arange(previous_count, min(self.seen, self.capacity), dtype=np.int64)]
        for sample, quota in zip(self.bands.values(), quotas):
            if len(sample.slots) > quota:
                free.append(sample.release(quota, self.rng))
        free = np.concatenate(free)
        offset = 0
        for (band, sample), quota in zip(self.bands.items(), quotas):
            if band in arrivals:
                end = offset + quota - len(sample.slots)
                sample.add(self.patches, patches, arrivals[band], free[offset:end], self.rng)
                offset = end

    def shuffled(self):
        patches = self.patches[:min(self.seen, self.capacity)]
        self.rng.shuffle(patches)
        return patches


def _capacity_per_zoom(args):
    # Reserve memory for worker libraries, warps, validity masks, patch
    # selection, and prefetched results before budgeting the reservoirs.
    workers = max(1, args.workers)
    map_pixels = args.map_size**2
    worker_bytes = workers * (384 * 1024**2 + 32 * map_pixels)
    window_records = sum((args.map_size // (2 ** (14 - zoom) * args.patch_size))**2 for zoom in ZOOMS)
    window_bytes = window_records * args.patch_size**2 * FLOAT_BYTES
    queued_windows = args.workers * args.prefetch_factor + 1
    reserve = 512 * 1024**2 + worker_bytes + (queued_windows + 3) * window_bytes
    patch_bytes = args.patch_size**2 * FLOAT_BYTES
    # Budget slot indices for all four zooms and scratch space for rebalancing
    # one zoom at a time.
    index_bytes = np.dtype(np.int64).itemsize
    bytes_per_slot = len(ZOOMS) * (patch_bytes + 2 * index_bytes) + 4 * index_bytes + 1
    return (int(args.memory_gb * 10**9) - reserve) // bytes_per_slot


def _chunk_bounds(total, index, chunks):
    return index * total // chunks, (index + 1) * total // chunks


def _parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-size", type=int, default=10)
    parser.add_argument("--target-patches", type=int, default=30_000_000, help="Target per zoom")
    parser.add_argument("--windows", type=int, default=250_000, help="Total shared window draws")
    parser.add_argument("--memory-gb", type=float, default=24, help="Working-memory budget in decimal GB")
    parser.add_argument("--map-size", type=int, default=2048)
    parser.add_argument("--source-dir", type=Path,
                        default=configured_path("FABDEM_SOURCE_DIR", DEFAULT_DATA_DIR / "fabdem_v12"))
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_FABDEM_BASE_DIR)
    parser.add_argument("--replace", action="store_true", help="Replace the existing dataset after all chunks finish")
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
    if min(args.patch_size, args.target_patches, args.windows, args.prefetch_factor) <= 0:
        parser.error("Patch size, target count, window count, and prefetch factor must be positive")
    if args.workers < 0 or (args.seed is not None and args.seed < 0):
        parser.error("Worker count and seed must be nonnegative")
    if args.map_size < args.patch_size * 2 ** (14 - min(ZOOMS)):
        parser.error("Map size must fit at least one complete z11 patch")
    if not math.isfinite(args.memory_gb) or args.memory_gb <= 0 or _capacity_per_zoom(args) < 1:
        parser.error("Memory budget must leave room for patch reservoirs. Reduce workers or increase --memory-gb.")
    return args


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json(path, document):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as file:
        json.dump(document, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def _write_chunk(directory, patches, chunk_index, chunks):
    directory.mkdir(parents=True, exist_ok=True)
    records_per_shard = max(1, SHARD_BYTES // (patches.shape[1] * FLOAT_BYTES))
    for shard, start in enumerate(range(0, len(patches), records_per_shard)):
        # Interleave chunks in the reader's sorted order and make incomplete
        # writes identifiable by their chunk number on restart.
        number = shard * chunks + chunk_index
        with (directory / f"shard-{number:09d}").open("wb") as file:
            patches[start:start + records_per_shard].tofile(file)
            file.flush()
            os.fsync(file.fileno())
    _sync_directory(directory)
    _sync_directory(directory.parent)


def _log_window(writer, index, preview, patches, reservoirs):
    from torch import from_numpy

    from terrain_higan.visualization import elevation_to_terrain_rgb

    if preview is not None:
        invalid = from_numpy(~np.isfinite(preview) | (preview == NODATA))
        terrain = elevation_to_terrain_rgb(from_numpy(preview).masked_fill(invalid, 0))
        terrain[:, invalid] = 0
        writer.add_image("previews/map", terrain, index)
    for zoom, candidates, reservoir in zip(ZOOMS, patches, reservoirs):
        writer.add_scalar(f"sampling/z{zoom}/candidates_per_window", len(candidates), index)
        writer.add_scalar(f"sampling/z{zoom}/chunk_candidates_seen", reservoir.seen, index)
        writer.add_scalar(f"sampling/z{zoom}/chunk_retained", min(reservoir.seen, reservoir.capacity), index)
        if preview is not None and len(candidates):
            size = math.isqrt(candidates.shape[1])
            patch = from_numpy(candidates[0].reshape(size, size))
            writer.add_image(f"previews/z{zoom}/patch", elevation_to_terrain_rgb(patch), index)


def _sample_chunks(args, staging, progress, capacity):
    from torch.utils.tensorboard import SummaryWriter

    steps = progress["completed_chunks"]
    chunks = progress["chunks"]
    quota_max = (args.target_patches + chunks - 1) // chunks
    if quota_max > capacity:
        raise ValueError("The recorded chunk size exceeds this memory budget")
    directories = [staging / f"z{zoom}" / f"{args.patch_size}x{args.patch_size}" for zoom in ZOOMS]
    for directory in directories:
        for path in directory.glob("shard-*"):
            if int(path.name.removeprefix("shard-")) % chunks >= len(steps):
                path.unlink()
    if len(steps) == chunks:
        return directories

    tiles = tile_index(args.source_dir)
    seed = progress["seed"]
    sampler = PatchSampler(tiles, args.map_size, args.patch_size, seed)
    start_window, _ = _chunk_bounds(args.windows, len(steps), chunks)
    windows = range(start_window, args.windows)
    print(f"Sampling {args.windows:,} shared windows with seed {seed} in {chunks:,} chunks "
          f"of up to {quota_max:,} patches per zoom. Starting at window {start_window + 1:,}.", flush=True)
    print(f'TensorBoard logs: {progress["tensorboard_log_dir"]}', flush=True)
    with SummaryWriter(progress["tensorboard_log_dir"], purge_step=start_window + 1) as writer, closing(
        map_batches(sampler, windows, args.workers, args.prefetch_factor)
    ) as batches:
        for chunk in range(len(steps), chunks):
            start, stop = _chunk_bounds(args.windows, chunk, chunks)
            patch_start, patch_stop = _chunk_bounds(args.target_patches, chunk, chunks)
            quota = patch_stop - patch_start
            reservoirs = [
                ElevationBandReservoir(quota, args.patch_size, np.random.default_rng([seed, chunk, zoom, 1]))
                for zoom in ZOOMS
            ]
            for index in range(start + 1, stop + 1):
                patches, preview = next(batches)
                for reservoir, candidates in zip(reservoirs, patches):
                    reservoir.add(candidates)
                if index == start + 1 or index % 100 == 0 or index == stop:
                    _log_window(writer, index, preview, patches, reservoirs)
            retained = []
            for directory, reservoir in zip(directories, reservoirs):
                selected = reservoir.shuffled()
                _write_chunk(directory, selected, chunk, chunks)
                retained.append(len(selected))
            counts = [reservoir.seen for reservoir in reservoirs]
            steps.append({
                "windows": stop, "candidates": counts, "retained": retained,
                "candidate_elevation_extrema_m": [reservoir.extrema for reservoir in reservoirs],
                "retained_by_mean_band": [
                    {band: len(sample.slots) for band, sample in reservoir.bands.items()}
                    for reservoir in reservoirs
                ],
            })
            _write_json(staging / "sampling-progress.json", progress)
            print(f"Committed chunk {chunk + 1:,}/{chunks:,} after {stop:,} windows", flush=True)
            for zoom, seen, count in zip(ZOOMS, counts, retained):
                print(f"  z{zoom}: retained {count:,}/{quota:,} from {seen:,} eligible patches", flush=True)
            del selected, reservoirs, reservoir
    return directories


def _link_existing_entry(source, destination):
    """Carry unrelated files into the replacement without copying their payloads."""
    if source.is_symlink():
        target = source.readlink()
        if not destination.is_symlink() or destination.readlink() != target:
            destination.symlink_to(target)
    elif source.is_dir():
        destination.mkdir(exist_ok=True)
        for child in source.iterdir():
            _link_existing_entry(child, destination / child.name)
        _sync_directory(destination)
    elif not destination.exists() or not destination.samefile(source):
        os.link(source, destination)


def _preserve_other_datasets(output, staging, patch_size):
    zoom_dirs = {f"z{zoom}" for zoom in ZOOMS}
    patch_dir = f"{patch_size}x{patch_size}"
    for child in output.iterdir():
        if child.name in {"sampling-progress.json", "writer.lock"}:
            continue
        if child.name in zoom_dirs:
            for entry in child.iterdir():
                if entry.name != patch_dir:
                    _link_existing_entry(entry, staging / child.name / entry.name)
            _sync_directory(staging / child.name)
        else:
            _link_existing_entry(child, staging / child.name)
    _sync_directory(staging)


def _publish_dataset(args, output, staging, progress):
    backup_name = progress.get("backup_name")
    replacing = output.exists()
    if replacing:
        if not args.replace:
            raise FileExistsError(f"Dataset already exists: {output}. Use --replace to replace it.")
        if backup_name is None:
            backup_name = f"{output.name}.previous-{time.time_ns()}"
            progress["backup_name"] = backup_name
            _write_json(staging / "sampling-progress.json", progress)
        _preserve_other_datasets(output, staging, args.patch_size)

    backup = output.with_name(backup_name) if backup_name is not None else None
    if replacing:
        if backup.exists():
            raise FileExistsError(f"Dataset backup already exists: {backup}")
        output.rename(backup)
    try:
        _sync_directory(output.parent)
        staging.rename(output)
    except BaseException:
        if backup is not None and backup.exists() and not output.exists():
            backup.rename(output)
            _sync_directory(output.parent)
        raise
    _sync_directory(output.parent)
    if backup is not None:
        print(f"Previous dataset saved at {backup}", flush=True)


def main(argv=None):
    args = _parse_arguments(argv)
    options = {
        "source_dir": str(args.source_dir.resolve()), "patch_size": args.patch_size, "map_size": args.map_size,
        "windows": args.windows, "target_patches": args.target_patches,
        "mean_elevation_band_m": MEAN_ELEVATION_BAND_M, "sampling": "balanced_elevation_bands",
        "nodata_repair_below_m": NODATA_REPAIR_BELOW_M,
    }
    output = args.base_dir.resolve()
    staging = output.with_name(f".{output.name}.sampling")
    capacity = _capacity_per_zoom(args)

    if output.exists() and not output.is_dir():
        raise NotADirectoryError(output)
    if output.is_dir() and not staging.exists():
        checkpoint = output / "sampling-progress.json"
        if checkpoint.is_file():
            progress = json.loads(checkpoint.read_text())
            if (progress["options"] == options and len(progress["completed_chunks"]) == progress["chunks"]
                    and args.seed in (None, progress["seed"])):
                print(f"Dataset already complete at {output}", flush=True)
                return
        if not args.replace:
            raise FileExistsError(f"Dataset already exists: {output}. Use --replace to replace it.")

    staging.mkdir(parents=True, exist_ok=True)
    with (staging / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() and not args.replace:
            raise FileExistsError(f"Dataset already exists: {output}. Use --replace to replace it.")
        checkpoint = staging / "sampling-progress.json"
        if checkpoint.exists():
            progress = json.loads(checkpoint.read_text())
            if progress["options"] != options or args.seed not in (None, progress["seed"]):
                raise ValueError(f"Resume settings differ from {checkpoint}. Use the original sampling settings.")
        else:
            chunks = (args.target_patches + capacity - 1) // capacity
            if chunks > args.windows:
                raise ValueError("Memory budget requires more chunks than window draws")
            seed = args.seed if args.seed is not None else np.random.SeedSequence().entropy
            log_dir = args.runs_dir / f"z11-z14_{time.time_ns()}"
            progress = {
                "options": options, "seed": seed, "chunks": chunks, "completed_chunks": [],
                "tensorboard_log_dir": str(log_dir.resolve()),
            }
            _write_json(checkpoint, progress)

        directories = _sample_chunks(args, staging, progress, capacity)
        counts = [sum(chunk["retained"][index] for chunk in progress["completed_chunks"])
                  for index in range(len(ZOOMS))]
        for index, (zoom, directory, count) in enumerate(zip(ZOOMS, directories, counts)):
            if not count:
                raise ValueError(f"No eligible patches for z{zoom} in {args.windows:,} windows")
            extrema = {}
            retained_by_band = {}
            for chunk in progress["completed_chunks"]:
                for band, (minimum, maximum) in chunk["candidate_elevation_extrema_m"][index].items():
                    _extend_elevation_extrema(extrema, int(band), minimum, maximum)
                for band, retained in chunk["retained_by_mean_band"][index].items():
                    band = int(band)
                    retained_by_band[band] = retained_by_band.get(band, 0) + retained
            metadata = options | {
                "z_level": zoom, "seed": progress["seed"], "patch_count": count, "chunks": progress["chunks"],
                "candidate_count": sum(chunk["candidates"][index] for chunk in progress["completed_chunks"]),
                "candidate_elevation_extrema_m": dict(sorted(extrema.items())),
                "retained_by_mean_band": dict(sorted(retained_by_band.items())),
                "tensorboard_log_dir": progress["tensorboard_log_dir"],
                "source_meters_per_pixel": METERS_PER_SOURCE_PIXEL,
                "output_meters_per_pixel": METERS_PER_SOURCE_PIXEL * 2 ** (14 - zoom),
            }
            _write_json(directory / "sampling.json", metadata)
            if count < args.target_patches:
                print(f"WARNING: z{zoom} retained {count:,} of {args.target_patches:,} target patches", flush=True)
        _publish_dataset(args, output, staging, progress)
    print(f"Published z11–z14 FABDEM shards at {output}", flush=True)


if __name__ == "__main__":
    main()
