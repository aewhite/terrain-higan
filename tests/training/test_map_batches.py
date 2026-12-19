import numpy as np
import pytest

from terrain_higan.training.map_batches import MapBatchSource, load_map_batch, map_batch_paths


def test_cursor_crosses_files_wraps_and_supports_start_offset(tmp_path):
    maps = np.arange(5, dtype=np.float32)[:, None, None, None] * np.ones((1, 1, 8, 8), dtype=np.float32)
    np.save(tmp_path / "maps_000000.npy", maps[:2])
    np.save(tmp_path / "maps_000001.npy", maps[2:])
    source = MapBatchSource(tmp_path, map_size=8)
    np.testing.assert_array_equal(source.take(4)[:, 0, 0, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(source.take(4)[:, 0, 0, 0], [4, 0, 1, 2])
    offset_source = MapBatchSource(tmp_path, map_size=8, start_sample=7)
    np.testing.assert_array_equal(offset_source.take(4)[:, 0, 0, 0], [2, 3, 4, 0])


@pytest.mark.parametrize(("shape", "dtype", "message"), [
    ((4, 1, 8, 9), np.float32, "square maps"),
    ((4, 2, 8, 8), np.float32, "square maps"),
    ((4, 1, 8, 8), np.float64, "float32"),
    ((0, 1, 8, 8), np.float32, "no samples"),
    ((4, 1, 7, 7), np.float32, "8x8"),
])
def test_load_rejects_batches_outside_the_pool_format(tmp_path, shape, dtype, message):
    path = tmp_path / "maps_000000.npy"
    np.save(path, np.zeros(shape, dtype=dtype))
    with pytest.raises(ValueError, match=message):
        load_map_batch(path, map_size=8)


def test_discovery_ignores_unpublished_batches_and_sorts_by_file_number(tmp_path):
    (tmp_path / "maps_999998.tmp.npy").touch()
    with pytest.raises(FileNotFoundError, match="No generated map batches"):
        map_batch_paths(tmp_path)
    names = ["maps_999999.npy", "maps_1000000.npy"]
    for name in reversed(names):
        (tmp_path / name).touch()
    assert [path.name for path in map_batch_paths(tmp_path)] == names
