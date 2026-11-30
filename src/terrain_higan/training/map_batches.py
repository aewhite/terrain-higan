"""Sequential materialized-map batches shared by generation and training."""
from pathlib import Path

import numpy as np


class MapBatchSource:
    """Read B1HW samples from NumPy memmaps, retaining the cursor across calls."""

    def __init__(self, directory: Path, *, map_size: int, start_sample: int = 0) -> None:
        self._paths = sorted(directory.glob("maps_*.npy"))
        if not self._paths:
            raise FileNotFoundError(f"No generated map batches found in {directory}")
        self._batches = [np.load(path, mmap_mode="r") for path in self._paths]
        for path, batch in zip(self._paths, self._batches):
            if batch.ndim != 4 or batch.shape[1:] != (1, map_size, map_size):
                raise ValueError(f"Expected B1{map_size}x{map_size} maps in {path}, got {batch.shape}")
        self._sample_count = sum(batch.shape[0] for batch in self._batches)
        if self._sample_count == 0:
            raise ValueError(f"Generated map batches in {directory} contain no samples")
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
