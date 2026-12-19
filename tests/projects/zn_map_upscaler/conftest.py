import pytest

from terrain_higan.training.patch_calibration import (
    AsinhFit, PatchCalibration, PatchValueRanges,
    ValueRange, save_patch_calibration,
)


@pytest.fixture
def write_calibration():
    def write(config):
        residual = AsinhFit(vs=1.5, vh=4.0, stddev=1.0, peak=5.0)
        elevation = ValueRange(-2.0, 1.0)
        bounds = ValueRange(-0.25, 0.5)
        calibration = PatchCalibration(
            z_level=config.z_level, patch_size=config.patch_size, sample_count=4,
            batch_size=4, noise_std_m=0.001, noise_seed=0,
            residual_asinh_fit=residual, range_patch_count=4,
            ranges=PatchValueRanges(elevation, bounds),
            residual_geometric_mean=0.125,
            cardinal_difference_asinh_divisor=0.2,
            critic_difference_asinh_divisor=0.25,
        )
        save_patch_calibration(calibration, stats_dir=config.analysis_dir)
        return calibration

    return write
