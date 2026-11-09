"""Small on-disk calibration for tests; never read developer training data."""
from dataclasses import asdict
import json

import pytest

from terrain_higan import dataset_stats
from terrain_higan.etopo.dct_scaling import synthetic_transform


@pytest.fixture(scope="session", autouse=True)
def _dataset_calibration(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("dataset-calibration")
    monkeypatch = pytest.MonkeyPatch()
    root = tmp_path / "stats"
    for z in range(21):
        path = root / f"z{z}"
        path.mkdir(parents=True)
        stats = dataset_stats.TerrainStats(
            z, -2000.0 + 10 * z, 2400.0 + 20 * z, 0.1, 0.2, 100,
            -3.0, 4.0, -1.0, 1.0, -2.0, 2.0,
        )
        document = {"format_version": 3, "stats": asdict(stats)}
        if z == 11:
            document["dct_log_magnitude_shift"] = [
                [0.0 if u == v == 0 else -0.2 - 0.03 * (u + v) for v in range(10)] for u in range(10)
            ]
        (path / "stats.json").write_text(json.dumps(document))
    monkeypatch.setattr(dataset_stats, "DEFAULT_STATS_DIR", root)
    monkeypatch.setattr(dataset_stats, "BUNDLED_STATS_DIR", tmp_path / "absent-bundle")
    dataset_stats.load_dataset_stats.cache_clear()
    yield root
    dataset_stats.load_dataset_stats.cache_clear()
    monkeypatch.undo()


@pytest.fixture(autouse=True)
def dataset_calibration(_dataset_calibration):
    synthetic_transform.cache_clear()
    dataset_stats.load_dataset_stats.cache_clear()
    yield _dataset_calibration
    synthetic_transform.cache_clear()
    dataset_stats.load_dataset_stats.cache_clear()
