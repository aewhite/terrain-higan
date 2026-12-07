import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from terrain_higan.etopo.dataloader import _discover_shards, iter_raw_patch_batches
from terrain_higan.fabdem import process_fabdem as process
from terrain_higan.fabdem.raster import NODATA, MapSampler


def _tile(path, west, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    resolution = 1 / 256
    with rasterio.open(path, "w", driver="GTiff", count=1, width=256, height=256,
                       dtype="float32", nodata=NODATA, crs="EPSG:4326",
                       transform=from_origin(west - resolution / 2, 1 + resolution / 2,
                                             resolution, resolution)) as dataset:
        dataset.write(np.full((256, 256), value, dtype=np.float32), 1)
    return path


@pytest.mark.parametrize("longitude", [179.999, -179.999, 0.0])
def test_rotated_window_crosses_tile_boundary(tmp_path, longitude):
    left, right = (-1, 0) if longitude == 0 else (179, -180)
    tiles = {(0, left): _tile(tmp_path / "left.tif", left, 0),
             (0, right): _tile(tmp_path / "right.tif", right, 2)}
    result = MapSampler(tiles, 128).read(0.5, longitude, 31)
    assert (result != NODATA).all()
    assert result[64, 0] == 0
    assert result[64, -1] == 2
    assert ((result > 0) & (result < 2)).any()

    del tiles[0, right]
    result = MapSampler(tiles, 128).read(0.5, longitude, 31)
    assert result[64, 0] == 0
    assert result[64, -1] == NODATA


def test_trim_preserves_interior_holes_and_valid_zero():
    data = np.full((7, 8), NODATA, dtype=np.float32)
    data[1, 2] = 0
    data[5, 6] = -4
    trimmed, valid = process.trim_map(data)
    assert trimmed.shape == (5, 5)
    assert valid.sum() == 2
    assert trimmed[0, 0] == 0
    assert not valid[2, 2]
    assert process.trim_map(data[:1])[0].shape == (0, 0)


def test_pool_observed_and_missing_cells():
    data = np.array([[2, 2, 2, 2, 2, NODATA, 2, NODATA],
                     [1, 3, 1, NODATA, NODATA, 1, NODATA, NODATA]], dtype=np.float32)
    pooled, valid = process.pool_map(data, data != NODATA, 2)
    np.testing.assert_allclose(pooled[valid], [2, 1.25, 0.5])
    np.testing.assert_array_equal(valid, [[True, True, True, False]])
    _, unpooled_valid = process.pool_map(data, data != NODATA, 1)
    np.testing.assert_array_equal(unpooled_valid, data != NODATA)


def test_gap_extrapolation_matches_example():
    cells = np.array([[4, 2, 2, 1, NODATA, NODATA, NODATA, NODATA]], dtype=np.float32)
    totals = np.array([9.0])
    process._fill_cell_means(cells, cells != NODATA, totals, np.array([0]), 8)
    assert totals[0] / 8 == 0.5


def test_selection_exhausts_valid_disjoint_crops():
    data = np.arange(100, dtype=np.float32).reshape(10, 10)
    valid = np.ones(data.shape, dtype=bool)
    valid[3:5, 1:3] = False
    patches = process.select_patches(data, valid, 3, np.random.default_rng(12)).astype(int)
    used = np.zeros(data.size, dtype=bool)
    assert len(patches) > 1
    assert np.unique(patches).size == patches.size
    assert valid.ravel()[patches].all()
    used[patches] = True
    remaining = valid & ~used.reshape(data.shape)
    assert not np.lib.stride_tricks.sliding_window_view(remaining, (3, 3)).all(axis=(2, 3)).any()


@pytest.mark.parametrize("buffer_size", [1, 8, 64])
def test_shuffle_writes_exactly_once(buffer_size):
    maps = np.arange(60, dtype=np.float32).reshape(6, 10, 1)
    batches = process.shuffled_batches(maps, 1, 53, buffer_size, np.random.default_rng(4))
    patches = np.concatenate(list(batches)).ravel()
    np.testing.assert_array_equal(np.sort(patches), np.arange(53))
    if buffer_size > 1:
        assert not np.array_equal(patches, np.arange(53))


def test_worker_default_uses_physical_cores(monkeypatch):
    monkeypatch.setattr(process, "physical_core_count", lambda: 7)
    assert process._parse_arguments(["--z-level", "11"]).workers == 7
    assert process._parse_arguments(["--z-level", "11", "--workers", "0"]).workers == 0


def test_direct_script_with_workers_matches_inline_output(tmp_path):
    source_dir = tmp_path / "source"
    name = "N00E000_FABDEM_V1-2.tif"
    path = _tile(source_dir / "tiles" / "group" / name, 0, 0)
    with rasterio.open(path, "r+") as dataset:
        dataset.write(np.arange(256**2, dtype=np.float32).reshape(256, 256), 1)
    (source_dir / "FABDEM_v1-2_tiles.geojson").write_text(
        '{"features": [{"properties": {"file_name_corrected": "' + name + '"}}]}')
    outputs = []
    for workers in (0, 2):
        out = tmp_path / f"out-{workers}"
        args = ["--z-level", "12", "--patch-size", "2", "--map-size", "32",
                "--target-patches", "100", "--shuffle-buffer-size", "13", "--seed", "21",
                "--workers", str(workers), "--source-dir", str(source_dir), "--base-dir", str(out),
                "--runs-dir", str(tmp_path / "runs")]
        if workers:
            script = Path(process.__file__).resolve()
            search_paths = [str(script.parents[2])]
            if pythonpath := os.environ.get("PYTHONPATH"):
                search_paths.append(pythonpath)
            subprocess.run([sys.executable, str(script), *args], check=True, cwd=tmp_path,
                           env=os.environ | {"PYTHONPATH": os.pathsep.join(search_paths)})
        else:
            process.main(args)
        shards = _discover_shards(out, 12, 2)
        batches = list(iter_raw_patch_batches(shards, 2, 11))
        assert sum(len(batch) for batch in batches) == 100
        assert batches[0].shape[1:] == (1, 2, 2)
        outputs.append(b"".join(path.read_bytes() for path in shards))
        metadata = json.loads((shards[0].parent / "sampling.json").read_text())
        events = EventAccumulator(metadata["tensorboard_log_dir"]).Reload()
        assert events.Scalars("sampling/accepted_patches")[-1].value == 100
        assert events.Images("previews/map")
        assert events.Images("previews/patch")
        with pytest.raises(FileExistsError):
            process.main(args)
    assert outputs[0] == outputs[1]
