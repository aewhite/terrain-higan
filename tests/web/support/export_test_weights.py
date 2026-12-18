"""Export a small, untrained chain for isolated browser/runtime contract checks."""
import argparse
from pathlib import Path

import torch

from terrain_higan.dataset_stats import TerrainStats, ElevationNormalization
from terrain_higan.projects.z0_generator.config import Z0GeneratorConfig
from terrain_higan.projects.z0_generator.models import Z0Generator
from terrain_higan.projects.z0_generator.export import export_z0_generator
from terrain_higan.projects.zn_map_upscaler.config import ZnUpscalerConfig
from terrain_higan.projects.zn_map_upscaler.models import UpscalerCalibration, ZnUpscalerModel
from terrain_higan.projects.zn_map_upscaler.save import save_zn_map_upscaler
from terrain_higan.training.patch_calibration import ValueRange


def export_test_weights(output: Path):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    stats = [TerrainStats(z, -2000 + 10 * z, 2400 + 20 * z, 0.1, 0.2,
                          100, -3, 4, -1, 1, -2, 2) for z in range(21)]
    normalization = ElevationNormalization(stats[0].elevation_mean_m, stats[0].elevation_std_m)
    export_z0_generator(
        Z0Generator(stats=stats[0], normalization=normalization), Z0GeneratorConfig(),
        output_dir=output / "z0_generator/latest", update_latest=False,
    )
    # Keep the untrained residual chain within the synthetic terrain's calibrated bounds.
    calibration = UpscalerCalibration(
        residual_vs=1.0,
        residual_vh=4.0,
        cardinal_difference_asinh_divisor=0.125,
        residual=ValueRange(-0.2, 0.2),
        elevation=ValueRange(stats[0].dataset_minimum_value, stats[0].dataset_maximum_value),
    )
    for z in range(1, 21):
        config = ZnUpscalerConfig(z_level=z)
        model = ZnUpscalerModel(
            layer_specs="c8/k5 c4/k3/d2 c2/k5 c1/k3",
            calibration=calibration,
        )
        save_zn_map_upscaler(model, config,
                            output_dir=output / f"zn_map_upscaler/{config.level_name}/latest",
                            update_latest=False, elevation_normalization=normalization)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export_test_weights(parser.parse_args().output)
