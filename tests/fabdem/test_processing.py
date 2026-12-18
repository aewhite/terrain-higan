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
    rng = np.random.default_rng(10)
    valid = data != NODATA
    pooled = process.select_patches(data, valid, 1, rng, factor=2)
    np.testing.assert_allclose(np.sort(pooled.ravel()), [0.5, 1.25, 2])
    unpooled = process.select_patches(data, valid, 1, rng)
    np.testing.assert_array_equal(np.sort(unpooled.ravel()), np.sort(data[valid]))


@pytest.mark.parametrize(("other_cell", "expected"), [(49, [-10, 100, 100, 49]), (50, None), (100, None)])
def test_patch_repair_requires_a_low_observed_cell(other_cell, expected):
    data = np.full((4, 4), 100, dtype=np.float32)
    data[0, :2] = NODATA
    data[1, :2] = [60, 200]  # Its observed mean is 130 m, but repair would bring it to -10 m.
    data[2:, 2:] = other_cell
    patches = process.select_patches(data, data != NODATA, 2, np.random.default_rng(10), factor=2)

    if expected is None:
        assert patches.shape == (0, 4)
    else:
        np.testing.assert_array_equal(patches, [expected])


def test_patch_repair_checks_each_patch_independently():
    data = np.full((4, 16), 100, dtype=np.float32)
    data[0, :2] = NODATA
    data[:, 4:6] = NODATA
    data[0, 6:8] = NODATA
    data[2:, 8:10] = 20
    data[:, 10:12] = NODATA
    patches = process.select_patches(data, data != NODATA, 2, np.random.default_rng(10), factor=2)

    assert patches.shape == (2, 4)
    assert {tuple(patch) for patch in patches} == {(100, 100, 100, 20), (100, 100, 100, 100)}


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


def test_reservoir_fill_and_batch_replacements():
    class Draws:
        def integers(self, high):
            np.testing.assert_array_equal(high, [4, 5, 6, 7, 8])
            return np.array([1, 3, 1, 0, 6])

    sample = process.BandSample()
    buffer = np.empty((3, 1), dtype=np.float32)
    patches = np.arange(8, dtype=np.float32).reshape(-1, 1)
    sample.add(buffer, patches, np.arange(2), np.arange(2), Draws())
    sample.add(buffer, patches, np.arange(2, 8), np.array([2]), Draws())
    np.testing.assert_array_equal(buffer.ravel(), [6, 5, 2])
    assert sample.seen == 8


@pytest.mark.parametrize(("capacity", "expected"), [
    (1, {0: 1}), (12, {-100: 2, 0: 5, 400: 5}), (120, {-100: 2, 0: 70, 400: 30}),
])
def test_elevation_bands_balance_the_entire_chunk(capacity, expected):
    reservoir = process.ElevationBandReservoir(capacity, 1, np.random.default_rng(14))
    common = np.arange(70, dtype=np.float32)
    high = np.arange(450, 480, dtype=np.float32)
    rare = np.array([-60, -50], dtype=np.float32)
    for batch in (common[:30], high[:15], np.r_[common[30:], high[15:], rare]):
        reservoir.add(batch.reshape(-1, 1))

    selected = reservoir.shuffled().ravel()
    bands, counts = np.unique(np.floor(selected / 100).astype(int) * 100, return_counts=True)
    assert dict(zip(bands, counts)) == expected
    assert len(np.unique(selected)) == len(selected)
    assert set(selected) <= set(np.r_[common, high, rare])
    assert reservoir.extrema == {-100: (-60, -50), 0: (0, 69), 400: (450, 479)}


def test_worker_default_uses_physical_cores(monkeypatch):
    monkeypatch.setattr(process, "physical_core_count", lambda: 7)
    assert process._parse_arguments([]).workers == 7
    assert process._parse_arguments(["--workers", "0"]).workers == 0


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
        args = ["--patch-size", "2", "--map-size", "32",
                "--target-patches", "20", "--windows", "32", "--seed", "21",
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
        zoom_outputs = []
        for zoom in process.ZOOMS:
            shards = _discover_shards(out, zoom, 2)
            batches = list(iter_raw_patch_batches(shards, 2, 11))
            assert sum(len(batch) for batch in batches) == 20
            assert batches[0].shape[1:] == (1, 2, 2)
            zoom_outputs.append(b"".join(path.read_bytes() for path in shards))
            metadata = json.loads((shards[0].parent / "sampling.json").read_text())
            assert metadata["candidate_elevation_extrema_m"]
            assert sum(metadata["retained_by_mean_band"].values()) == 20
            events = EventAccumulator(metadata["tensorboard_log_dir"]).Reload()
            final_sample = events.Scalars(f"sampling/z{zoom}/chunk_retained")[-1]
            assert (final_sample.step, final_sample.value) == (32, 20)
            assert events.Images(f"previews/z{zoom}/patch")
        outputs.append(zoom_outputs)
        assert events.Images("previews/map")
        process.main(args)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("replace", [False, True])
def test_chunk_resume_replays_only_the_uncommitted_windows(tmp_path, monkeypatch, replace):
    monkeypatch.setattr(process, "_capacity_per_zoom", lambda args: 6)
    monkeypatch.setattr(process, "tile_index", lambda path: {(0, 0): path / "unused.tif"})
    monkeypatch.setattr(process, "SHARD_BYTES", 48)
    visited = []

    def maps(sampler, windows, workers, prefetch_factor):
        for index in windows:
            visited.append(index)
            yield [np.full((1 if zoom == 14 else 3, 4), index * 20 + zoom, dtype=np.float32)
                   for zoom in process.ZOOMS], None

    monkeypatch.setattr(process, "map_batches", maps)
    args = ["--patch-size", "2", "--map-size", "16", "--windows", "12", "--target-patches", "16",
            "--seed", "24", "--workers", "0", "--runs-dir", str(tmp_path / "runs")]
    output = tmp_path / "resumed"
    output_args = [*args, "--base-dir", str(output)]
    old_shard = Path("z11/2x2/shard-000000")
    other_size = Path("z11/10x10/shard-000000")
    if replace:
        for path, contents in ((old_shard, b"old dataset"), (other_size, b"other patch size")):
            (output / path).parent.mkdir(parents=True, exist_ok=True)
            (output / path).write_bytes(contents)
        (output / "notes.txt").write_text("keep this")
        with pytest.raises(FileExistsError, match="--replace"):
            process.main(output_args)
        assert not visited
        output_args.append("--replace")
    original_write = process._write_chunk

    def interrupt(directory, patches, chunk_index, chunks):
        original_write(directory, patches, chunk_index, chunks)
        if chunk_index == 1:
            raise RuntimeError("interrupted")

    with monkeypatch.context() as stopped:
        stopped.setattr(process, "_write_chunk", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            process.main(output_args)
    assert visited == list(range(8))
    if replace:
        assert (output / old_shard).read_bytes() == b"old dataset"
        assert not list(tmp_path.glob("resumed.previous-*"))
    else:
        assert not output.exists()
    visited.clear()
    process.main(output_args)
    assert visited == list(range(4, 12))
    if replace:
        backup, = tmp_path.glob("resumed.previous-*")
        assert (backup / old_shard).read_bytes() == b"old dataset"
        assert (output / other_size).read_bytes() == b"other patch size"
        assert (output / "notes.txt").read_text() == "keep this"
        process.main(output_args)
        assert list(tmp_path.glob("resumed.previous-*")) == [backup]
        assert visited == list(range(4, 12))
    fresh = tmp_path / "fresh"
    process.main([*args, "--base-dir", str(fresh)])
    for zoom in process.ZOOMS:
        shards = _discover_shards(output, zoom, 2)
        assert sum(path.stat().st_size for path in shards) == (12 if zoom == 14 else 16) * 4 * 4
        assert [path.read_bytes() for path in shards] == [
            path.read_bytes() for path in _discover_shards(fresh, zoom, 2)
        ]
    progress = json.loads((output / "sampling-progress.json").read_text())
    assert [chunk["windows"] for chunk in progress["completed_chunks"]] == [4, 8, 12]
    assert [chunk["retained"] for chunk in progress["completed_chunks"]] == [
        [5, 5, 5, 4], [5, 5, 5, 4], [6, 6, 6, 4],
    ]
    z11_metadata = json.loads((output / "z11" / "2x2" / "sampling.json").read_text())
    assert z11_metadata["candidate_elevation_extrema_m"] == {
        "0": [11, 91], "100": [111, 191], "200": [211, 231],
    }


def test_failed_replacement_publication_restores_the_original_dataset(tmp_path, monkeypatch):
    output, staging = tmp_path / "dataset", tmp_path / ".dataset.sampling"
    output.mkdir()
    (output / "marker").write_text("old")
    staging.mkdir()
    for zoom in process.ZOOMS:
        (staging / f"z{zoom}/10x10").mkdir(parents=True)
    args = process._parse_arguments(["--replace", "--workers", "0"])
    progress = {}
    rename = Path.rename

    def fail_install(source, destination):
        if source == staging:
            assert not output.exists()
            raise OSError("interrupted publication")
        return rename(source, destination)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(Path, "rename", fail_install)
        with pytest.raises(OSError, match="interrupted publication"):
            process._publish_dataset(args, output, staging, progress)
    assert (output / "marker").read_text() == "old"
    assert staging.is_dir()
    backup = tmp_path / progress["backup_name"]
    assert not backup.exists()
    # Model abrupt termination after the first rename, before rollback can run.
    output.rename(backup)
    process._publish_dataset(args, output, staging, progress)
    assert (output / "z14/10x10").is_dir()
    assert (backup / "marker").read_text() == "old"
