"""Spectral scaling preserves means and attenuates each signed AC component."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import terrain_higan.etopo.analyze_patches as analysis
from terrain_higan.dataset_stats import load_dct_log_magnitude_shift
from terrain_higan.etopo.dct_scaling import DCTPatchTransform, dct_basis, dct_coefficients, real_targets


def test_round_trip_and_known_frequency_gains():
    basis = dct_basis()
    np.testing.assert_allclose(basis @ basis.T, np.eye(10), atol=1e-14)
    coefficients = np.zeros((2, 1, 10, 10))
    coefficients[:, :, 0, 0] = 120
    coefficients[:, :, 2, 3] = -8
    coefficients[:, :, 4, 1] = 5
    patches = basis.T @ coefficients @ basis
    shift = np.full((10, 10), -0.4)
    shift[2, 3] = -0.7
    shift[0, 0] = 0
    np.testing.assert_allclose(DCTPatchTransform(shift, 10)(patches), patches, atol=1e-13)
    for z in (11, 15, 20):
        transformed = DCTPatchTransform(shift, z)(patches)
        expected = coefficients * np.exp((z - 10) * shift)
        np.testing.assert_allclose(dct_coefficients(transformed), expected, atol=1e-13)
        np.testing.assert_allclose(transformed.mean((-2, -1)), patches.mean((-2, -1)), atol=1e-14)
        twice = DCTPatchTransform(shift, z)(DCTPatchTransform(shift, 11)(patches))
        direct = DCTPatchTransform(shift, z + 1)(patches)
        np.testing.assert_allclose(twice, direct, atol=1e-13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_numpy_torch_and_orientation_agree(dtype):
    patches = torch.randn(3, 1, 10, 10, dtype=dtype)
    patches[0].fill_(3.0)
    shift = load_dct_log_magnitude_shift()
    transform = DCTPatchTransform(shift, 15)
    target = transform(patches)
    torch.testing.assert_close(target[0], patches[0], rtol=0, atol=0)
    np.testing.assert_allclose(target.numpy(), transform(patches.numpy()), atol=3e-7, rtol=1e-5)
    for rotation in range(4):
        oriented = torch.rot90(patches, rotation, (-2, -1))
        expected = torch.rot90(target, rotation, (-2, -1))
        torch.testing.assert_close(transform(oriented), expected, atol=3e-7, rtol=1e-5)
        torch.testing.assert_close(transform(oriented.flip(-1)), expected.flip(-1), atol=3e-7, rtol=1e-5)
    torch.testing.assert_close(target.mean((-2, -1)), patches.mean((-2, -1)), atol=3e-7, rtol=1e-5)


def test_synthetic_residuals_and_sampled_divisor_use_previous_source():
    patches = torch.randn(3, 1, 10, 10)
    source = patches
    for z in range(11, 21):
        target = real_targets(patches, z)
        residuals = target - F.interpolate(F.avg_pool2d(source, 2), scale_factor=2, mode="nearest")
        torch.testing.assert_close(analysis._upscale_deltas(target, source_patches=source), F.pixel_unshuffle(residuals, 2))
        stats = analysis.analyze_patch_batches([target], z_level=z, patch_size=10, source_batches=[source]).dataset
        assert stats.training_residuals.moments.minimum == residuals.min().item()
        assert stats.training_residuals.moments.maximum == residuals.max().item()
        sample = analysis._analyze_sample(target, z, source_patches=source).calibration
        assert sample.residual_divisor_estimate == analysis._find_divisor(residuals.flatten())
        assert sample.maximum_absolute_residual == residuals.abs().max().item()
        source = target


@pytest.mark.cuda
def test_cuda_transform_matches_cpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    patches = torch.randn(4, 1, 10, 10)
    transform = DCTPatchTransform(load_dct_log_magnitude_shift(), 20)
    torch.testing.assert_close(transform(patches.cuda()).cpu(), transform(patches), atol=1e-6, rtol=1e-5)
