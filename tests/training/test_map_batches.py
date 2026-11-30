import numpy as np
import pytest

from terrain_higan.training.map_batches import MapBatchSource


def test_cursor_crosses_files_wraps_and_supports_start_offset(tmp_path):
    maps = np.arange(5, dtype=np.float32)[:, None, None, None] * np.ones((1, 1, 8, 8), dtype=np.float32)
    np.save(tmp_path / "maps_000000.npy", maps[:2])
    np.save(tmp_path / "maps_000001.npy", maps[2:])
    source = MapBatchSource(tmp_path, map_size=8)
    np.testing.assert_array_equal(source.take(4)[:, 0, 0, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(source.take(4)[:, 0, 0, 0], [4, 0, 1, 2])
    offset_source = MapBatchSource(tmp_path, map_size=8, start_sample=7)
    np.testing.assert_array_equal(offset_source.take(4)[:, 0, 0, 0], [2, 3, 4, 0])


def test_wrong_map_geometry_fails_before_sampling(tmp_path):
    np.save(tmp_path / "maps_000000.npy", np.zeros((4, 1, 8, 9), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected B1"):
        MapBatchSource(tmp_path, map_size=8)


def test_missing_or_empty_map_pools_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="No generated map batches"):
        MapBatchSource(tmp_path, map_size=8)
    np.save(tmp_path / "maps_000000.npy", np.empty((0, 1, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="contain no samples"):
        MapBatchSource(tmp_path, map_size=8)
