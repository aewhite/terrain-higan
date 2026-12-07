"""Draw balanced FABDEM and generated parent crops from disk."""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from terrain_higan.etopo.dataloader import _discover_shards
from terrain_higan.training.real_patches import random_crops

from .config import PARENT_SIZE


@dataclass(frozen=True)
class _SampleFile:
    path: Path
    shape: tuple[int, ...]
    raw: bool = False
    start: int = 0
    stop: int | None = None

    @property
    def count(self):
        return (self.shape[0] if self.stop is None else self.stop) - self.start


def _fabdem_shards(base_dir, z_level):
    size = 2 * PARENT_SIZE
    for path in _discover_shards(base_dir, z_level, size):
        count, remainder = divmod(path.stat().st_size, 4 * size**2)
        if remainder:
            raise ValueError(f"Shard contains a partial patch: {path}")
        if count:
            yield _SampleFile(path, (count, 1, size, size), raw=True)


def _generated_maps(directory):
    for path in sorted(directory.glob("maps_*.npy")):
        maps = np.load(path, mmap_mode="r", allow_pickle=False)
        if maps.ndim != 4 or maps.shape[1] != 1 or min(maps.shape[-2:]) < PARENT_SIZE:
            raise ValueError(f"Expected single-channel maps of at least 5x5 in {path}, got {maps.shape}")
        if len(maps):
            yield _SampleFile(path, maps.shape)


# Each loader worker has its own bounded cache because a full FABDEM zoom can
# contain more shards than the process file limit.
@lru_cache(maxsize=128)
def _read_file(path, raw_shape):
    if raw_shape is None:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    return np.memmap(path, mode="r", dtype=np.float32, shape=raw_shape)


class _RandomSamples:
    def __init__(self, files):
        self.files = files
        self.offsets = np.cumsum([0, *(file.count for file in files)])
        self.count = int(self.offsets[-1])

    def take(self, count, rng):
        indices = rng.choice(self.count, size=count, replace=False)
        file_indices = np.searchsorted(self.offsets[1:], indices, side="right")
        samples = np.empty((count, *self.files[0].shape[1:]), dtype=np.float32)
        for file_index in np.unique(file_indices):
            slots = np.flatnonzero(file_indices == file_index)
            file = self.files[file_index]
            records = _read_file(file.path, file.shape if file.raw else None)
            samples[slots] = records[indices[slots] - self.offsets[file_index] + file.start]
        return torch.from_numpy(samples)


def _split(files, fraction, rng, source):
    if sum(file.count for file in files) < 2:
        raise ValueError(f"Need at least two samples to split {source} into training and validation")
    if len(files) == 1:
        file = files[0]
        count = max(1, round(file.count * fraction))
        split = max(1, file.count - count)
        training, validation = [replace(file, stop=split)], [replace(file, start=split)]
    else:
        count = min(len(files) - 1, max(1, round(len(files) * fraction)))
        validation_indices = set(rng.choice(len(files), count, replace=False))
        training = [file for i, file in enumerate(files) if i not in validation_indices]
        validation = [file for i, file in enumerate(files) if i in validation_indices]
    return _RandomSamples(training), _RandomSamples(validation)


class RouterBatches:
    def __init__(self, fabdem, generated, *, normalization, seed):
        self.fabdem = fabdem
        self.generated = generated
        self.normalization = normalization
        self.seed = seed
        self.count_per_class = min(fabdem.count, generated.count)

    def sample(self, count, *, index=0):
        rng = np.random.default_rng([self.seed, index])
        crop_rng = torch.Generator().manual_seed(int(rng.integers(2**63)))
        targets = self.fabdem.take(count, rng)
        parents = F.avg_pool2d(targets, 2)
        parents = (parents - self.normalization.mean_m) / self.normalization.std_m
        maps = self.generated.take(count, rng)
        generated, _, _ = random_crops(maps, PARENT_SIZE, generator=crop_rng)
        return torch.cat((parents, generated)), torch.arange(2 * count).lt(count).float()


def open_batches(config, normalization):
    rng = np.random.default_rng(config.seed)
    fabdem = list(_fabdem_shards(config.base_dir, config.z_level))
    maps = list(_generated_maps(config.predecessor_dir))
    if maps and any(batch.shape[1:] != maps[0].shape[1:] for batch in maps):
        raise ValueError(f"Expected matching map dimensions in {config.predecessor_dir}")
    fabdem_train, fabdem_val = _split(fabdem, config.validation_fraction, rng, "FABDEM shards")
    maps_train, maps_val = _split(maps, config.validation_fraction, rng, str(config.predecessor_dir))
    train = RouterBatches(fabdem_train, maps_train, normalization=normalization, seed=config.seed + 1)
    validation = RouterBatches(fabdem_val, maps_val, normalization=normalization, seed=config.seed + 2)
    if config.patches_per_class > train.count_per_class:
        raise ValueError(f"--patches-per-class exceeds the {train.count_per_class} available training samples per class")
    return train, validation


class _TrainingBatches(Dataset):
    def __init__(self, batches, patches_per_class, num_steps):
        self.batches = batches
        self.patches_per_class = patches_per_class
        self.num_steps = num_steps

    def __len__(self):
        return self.num_steps

    def __getitem__(self, index):
        return self.batches.sample(self.patches_per_class, index=index)


def build_training_loader(config, batches, *, device):
    dataset = _TrainingBatches(batches, config.patches_per_class, config.num_steps)
    workers = config.loading_workers
    return DataLoader(
        dataset, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda",
        persistent_workers=workers > 0, prefetch_factor=config.prefetch_factor if workers else None,
        multiprocessing_context="spawn" if workers else None,
        generator=torch.Generator().manual_seed(config.seed),
    )
