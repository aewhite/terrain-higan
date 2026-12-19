"""File format and sequential CPU reads for materialized map pools."""
import re
from pathlib import Path

import numpy as np


def map_batch_paths(directory: Path, *, allow_empty: bool = False) -> list[Path]:
    """List published batches in file number order."""
    paths = sorted(
        (path for path in directory.glob("maps_*.npy") if re.fullmatch(r"maps_[0-9]+\.npy", path.name)),
        key=lambda path: int(path.stem.removeprefix("maps_")),
    )
    if not paths and not allow_empty:
        raise FileNotFoundError(f"No generated map batches found in {directory}")
    return paths


def load_map_batch(path: Path, *, map_size: int | None = None, mmap_mode: str = "r") -> np.ndarray:
    """Open a nonempty float32 batch of square, single-channel maps."""
    maps = np.load(path, mmap_mode=mmap_mode)
    if maps.ndim != 4 or maps.shape[1] != 1 or maps.shape[2] == 0 or maps.shape[2] != maps.shape[3]:
        raise ValueError(f"Expected square maps shaped (batch, 1, size, size) in {path}, got {maps.shape}")
    if maps.shape[0] == 0:
        raise ValueError(f"Map batch contains no samples: {path}")
    if maps.dtype != np.float32:
        raise ValueError(f"Expected float32 maps in {path}, got {maps.dtype}")
    if map_size is not None and maps.shape[-1] != map_size:
        raise ValueError(f"Expected {map_size}x{map_size} maps in {path}, got {maps.shape[-2:]}")
    return maps


class MapBatchSource:
    """Read B1HW samples from NumPy memmaps, retaining the cursor across calls."""

    def __init__(self, directory: Path, *, map_size: int, start_sample: int = 0) -> None:
        self._batches = [load_map_batch(path, map_size=map_size) for path in map_batch_paths(directory)]
        self._sample_count = sum(batch.shape[0] for batch in self._batches)
        self._batch_index = 0
        self._offset = 0
        self._advance(start_sample % self._sample_count)

    def take(self, count: int) -> np.ndarray:
        parts = []
        remaining = count
        while remaining:
            batch = self._batches[self._batch_index]
            take_count = min(remaining, batch.shape[0] - self._offset)
            parts.append(batch[self._offset:self._offset + take_count])
            self._advance(take_count)
            remaining -= take_count
        return np.concatenate(parts, axis=0)

    def _advance(self, count: int) -> None:
        while count:
            batch = self._batches[self._batch_index]
            step = min(count, batch.shape[0] - self._offset)
            self._offset += step
            count -= step
            if self._offset == batch.shape[0]:
                self._batch_index = (self._batch_index + 1) % len(self._batches)
                self._offset = 0
