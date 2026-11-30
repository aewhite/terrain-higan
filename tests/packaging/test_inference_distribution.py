"""Release staging checks with synthetic checkpoints."""

import importlib.util
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from safetensors.torch import save_file

from tests.fixtures.upscaler_calibration import TEST_UPSCALER_CALIBRATION

from terrain_higan.projects.z0_generator.models import Z0Generator
from terrain_higan.projects.zn_map_upscaler.models import ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import upscaler_layers

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_inference_distribution.py"
SPEC = importlib.util.spec_from_file_location("inference_release", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


class DistributionTests(unittest.TestCase):
    def test_weight_cli_defaults_ignore_environment(self):
        from unittest.mock import patch

        with patch.dict("os.environ", {"TERRAIN_HIGAN_WEIGHTS_DIR": "alternate-weights"}):
            self.assertEqual(release.parse_arguments([]).weights_dir, release.ROOT / ".local/weights")
            self.assertEqual(release.parse_arguments(["--weights-dir", "explicit"]).weights_dir, Path("explicit"))

    def test_missing_weights_fail_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                release.stage_project(root, root / "absent")
            self.assertEqual(list(root.iterdir()), [])

    def test_staging_is_self_contained_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "weights"
            for name in release.WEIGHT_PATHS:
                path = weights / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
                path.with_suffix(".onnx").write_bytes(b"not shipped")
            z0 = Z0Generator()
            save_file(z0.state_dict(), weights / release.WEIGHT_PATHS[0], metadata={
                "normalization": json.dumps(asdict(z0.normalization)),
            })
            z1 = ZnUpscalerModel("c4/k5 c2/k3/d2 c2/k5 c1/k3", calibration=TEST_UPSCALER_CALIBRATION)
            save_file(z1.state_dict(), weights / release.WEIGHT_PATHS[1], metadata={"layers": json.dumps(upscaler_layers(z1))})
            stage = root / "stage"
            stage.mkdir()
            release.stage_project(stage, weights)
            package = stage / "src"
            manifest_path = package / "terrain_higan/inference/weights/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(len(manifest["weights"]), 21)
            self.assertEqual({p.name for p in (package / "terrain_higan").iterdir()},
                             {"__init__.py", "inference", "demos"})
            subprocess.run([
                sys.executable, "-I", "-B", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
import torch
from terrain_higan.inference import TerrainWorld, denormalize_elevation
from terrain_higan.inference.weights import checkpoint_path, default_weights_dir

torch.set_num_threads(1)
root = default_weights_dir()
world = TerrainWorld.from_weights(seed=1, z0_path=root / checkpoint_path(0),
                                  upscaler_paths={1: root / checkpoint_path(1)})
terrain = world.generate(zoom=1, x=0, y=0, width=4, height=3)
assert terrain.shape == (1, 1, 3, 4) and torch.isfinite(terrain).all()
assert denormalize_elevation(0.0) == world.elevation_normalization().mean_m
assert all(name.startswith("terrain_higan.inference") for name in sys.modules
           if name.startswith("terrain_higan."))
""", str(package),
            ], check=True, capture_output=True, text=True)
            self.assertFalse(list(stage.rglob("*.onnx")))
            wheel = root / "test.whl"

            def make_wheel():
                with zipfile.ZipFile(wheel, "w") as archive:
                    for member in package.rglob("*"):
                        if member.is_file():
                            archive.write(member, member.relative_to(package).as_posix())

            make_wheel()
            release.inspect_wheel(wheel)
            (package / "terrain_higan/inference/weights" / release.WEIGHT_PATHS[0]).write_bytes(b"corrupt")
            make_wheel()
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                release.inspect_wheel(wheel)


if __name__ == "__main__":
    unittest.main()
