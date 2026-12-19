from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import cycle
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.paths import DEFAULT_DATA_DIR


DEFAULT_ETOPO_BASE_DIR = DEFAULT_DATA_DIR / "datasets" / "etopo2022" / "15s"
_PATCH_DTYPE = np.dtype(np.float32)


def _discover_shards(base_dir: Path | str, z_level: int, patch_size: int) -> list[Path]:
    data_dir = Path(base_dir) / f"z{z_level}" / f"{patch_size}x{patch_size}"
    shard_paths = sorted(data_dir.glob("shard-*"))
    if not shard_paths:
        raise FileNotFoundError(f"No patch shards found in {data_dir}")
    return shard_paths


def _shard_patch_count(path: Path, patch_size: int) -> int:
    count, remainder = divmod(path.stat().st_size, patch_size**2 * _PATCH_DTYPE.itemsize)
    if remainder:
        raise ValueError(f"Shard contains a partial patch: {path}")
    return count


def _read_patches(shard_file: BinaryIO, patches: np.ndarray) -> None:
    """Fill a contiguous buffer of whole float32 patches from one shard."""
    if shard_file.readinto(patches) != patches.nbytes:
        raise EOFError(f"Shard ended before its expected patch count: {shard_file.name}")


def iter_raw_patch_batches(
    shard_paths: Iterable[Path], patch_size: int, batch_size: int,
) -> Iterator[torch.Tensor]:
    """Read raw-meter patches in shard order, including each shard's final batch."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for path in shard_paths:
        patch_count = _shard_patch_count(path, patch_size)
        with path.open("rb") as shard_file:
            for offset in range(0, patch_count, batch_size):
                count = min(batch_size, patch_count - offset)
                patches = np.empty((count, 1, patch_size, patch_size), dtype=_PATCH_DTYPE)
                _read_patches(shard_file, patches)
                yield torch.from_numpy(patches)


class ETOPOShardIterableDataset(IterableDataset[torch.Tensor]):
    def __init__(
        self,
        base_dir: Path | str,
        z_level: int,
        patch_size: int,
        patches_per_batch: int,
        loop: bool = True,
    ) -> None:
        super().__init__()
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        if patches_per_batch <= 0:
            raise ValueError(f"patches_per_batch must be positive, got {patches_per_batch}")

        paths = _discover_shards(base_dir, z_level, patch_size)
        self._shards = [(path, _shard_patch_count(path, patch_size)) for path in paths]
        patch_count = sum(count for _, count in self._shards)
        if loop and not patch_count:
            raise ValueError(f"No patches found in {paths[0].parent}")
        self._complete_batch_count = patch_count // patches_per_batch
        normalization = load_elevation_normalization()
        self._elevation_mean_m = normalization.mean_m
        self._elevation_std_m = normalization.std_m
        self._patch_size = patch_size
        self._patches_per_batch = patches_per_batch
        self._loop = loop

    def __len__(self) -> int:
        if self._loop:
            raise TypeError("Looping ETOPOShardIterableDataset does not have a finite length")
        return self._complete_batch_count

    def __iter__(self) -> Iterator[torch.Tensor]:
        worker_info = get_worker_info()
        if worker_info is not None and worker_info.num_workers != 1:
            raise RuntimeError("ETOPOShardIterableDataset expects DataLoader(num_workers=1)")

        shards = cycle(self._shards) if self._loop else self._shards
        patches = np.empty((self._patches_per_batch, self._patch_size**2), dtype=_PATCH_DTYPE)
        batch = torch.from_numpy(patches).view(-1)
        filled = 0
        for path, remaining in shards:
            with path.open("rb") as shard_file:
                while remaining:
                    count = min(self._patches_per_batch - filled, remaining)
                    _read_patches(shard_file, patches[filled:filled + count])
                    filled += count
                    remaining -= count
                    if filled == self._patches_per_batch:
                        # Normalization allocates the output so the read buffer can be reused.
                        yield (batch - self._elevation_mean_m) / self._elevation_std_m
                        filled = 0


def build_etopo_shard_dataloader(
    *,
    base_dir: Path | str = DEFAULT_ETOPO_BASE_DIR,
    z_level: int,
    patch_size: int,
    patches_per_batch: int,
    loop: bool = True,
) -> DataLoader[torch.Tensor]:
    dataset = ETOPOShardIterableDataset(
        base_dir=base_dir,
        z_level=z_level,
        patch_size=patch_size,
        patches_per_batch=patches_per_batch,
        loop=loop,
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        prefetch_factor=2,
        pin_memory=True,
        persistent_workers=True,
    )
