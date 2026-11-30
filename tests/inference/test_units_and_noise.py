import numpy as np
import torch
import pytest

from terrain_higan import constants
from terrain_higan.dataset_stats import load_elevation_normalization
from terrain_higan.etopo import normalization
from terrain_higan.inference.noise import normal_field, upscaler_noise
from terrain_higan.inference import units
from terrain_higan.inference.units import meters_per_pixel


def test_training_and_inference_share_elevation_calibration() -> None:
    assert normalization.TERRAIN_STATS is constants.TERRAIN_STATS
    training_calibration = load_elevation_normalization()
    inference_calibration = units.ElevationNormalization(training_calibration.mean_m, training_calibration.std_m)
    for values in (
        -1234.5,
        np.array([-10000., 0., 8000.], dtype=np.float64),
        torch.tensor([-10000., 0., 8000.], dtype=torch.float64),
    ):
        training_values = normalization.normalize_elevation(values)
        inference_values = units.normalize_elevation(values, inference_calibration)
        if isinstance(values, torch.Tensor):
            torch.testing.assert_close(inference_values, training_values, rtol=0, atol=0)
            torch.testing.assert_close(units.denormalize_elevation(inference_values, inference_calibration), values, rtol=0, atol=1e-10)
        else:
            np.testing.assert_allclose(inference_values, training_values, rtol=0, atol=0)
            np.testing.assert_allclose(units.denormalize_elevation(inference_values, inference_calibration), values, rtol=0, atol=1e-10)


def test_meters_per_pixel_supports_the_full_requested_range() -> None:
    assert meters_per_pixel(10) == 512.0
    assert meters_per_pixel(19) == 1.0
    assert meters_per_pixel(20) == 0.5
    with pytest.raises(ValueError, match="0..20"):
        meters_per_pixel(21)


def test_noise_is_addressed_by_global_coordinates() -> None:
    whole = normal_field(seed=1234, zoom=7, x=-2, y=5, width=8, height=6)
    part = normal_field(seed=1234, zoom=7, x=1, y=7, width=3, height=2)

    assert torch.equal(part, whole[..., 2:4, 3:6])


def test_upscaler_noise_matches_pixel_shuffle_channel_order() -> None:
    noise = upscaler_noise(seed=7, zoom=3, x=10, y=-2, width=2, height=2)
    destination = normal_field(seed=7, zoom=3, x=20, y=-4, width=4, height=4)

    assert torch.equal(noise[:, 0:1], destination[..., 0::2, 0::2])
    assert torch.equal(noise[:, 1:2], destination[..., 0::2, 1::2])
    assert torch.equal(noise[:, 2:3], destination[..., 1::2, 0::2])
    assert torch.equal(noise[:, 3:4], destination[..., 1::2, 1::2])
    assert torch.equal(torch.nn.functional.pixel_shuffle(noise, upscale_factor=2), destination)
