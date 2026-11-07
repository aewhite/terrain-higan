"""Small on-disk calibration for tests; never read developer training data."""
from dataclasses import asdict
import json

import pytest

from terrain_higan import dataset_stats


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
            -3.0, 4.0, -1.0, 1.0,
        )
        (path / "stats.json").write_text(json.dumps({"format_version": 2, "stats": asdict(stats)}))
    monkeypatch.setattr(dataset_stats, "DEFAULT_STATS_DIR", root)
    monkeypatch.setattr(dataset_stats, "BUNDLED_STATS_DIR", tmp_path / "absent-bundle")
    dataset_stats.load_dataset_stats.cache_clear()
    yield root
    dataset_stats.load_dataset_stats.cache_clear()
    monkeypatch.undo()


@pytest.fixture(autouse=True)
def dataset_calibration(_dataset_calibration):
    dataset_stats.load_dataset_stats.cache_clear()
    yield _dataset_calibration
    dataset_stats.load_dataset_stats.cache_clear()
