from dataclasses import asdict
import json
"""Z0 concatenated-input geometry and exact input-dependency boundaries."""

import pytest
import torch
from safetensors.torch import save_file

from terrain_higan.inference.models import Z0Generator as InferenceZ0Generator
from terrain_higan.inference.weights import load_z0
from terrain_higan.projects.z0_generator.config import GENERATOR_SHRINK
from terrain_higan.projects.z0_generator.models import Z0Generator


def positive_model(model_class):
    """Keep every path active."""
    model = model_class().double()
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.weight.fill_(0.01)
                layer.bias.zero_()
    return model


@pytest.mark.parametrize("model_class", [Z0Generator, InferenceZ0Generator])
def test_cropped_noise_alignment_at_every_convolution(model_class):
    model = model_class()
    noise = torch.linspace(-7., 7., 2 * 25 * 29).reshape(2, 1, 25, 29)
    captured = []
    convolutions = [layer for layer in model.network if isinstance(layer, torch.nn.Conv2d)]
    handles = [layer.register_forward_pre_hook(lambda module, args: captured.append(args[0])) for layer in convolutions]
    with torch.no_grad():
        output = model(noise)
    for handle in handles:
        handle.remove()
    margin = 0
    for index, layer in enumerate(convolutions):
        assert layer.kernel_size[0] % 2 == 1
        assert layer.padding == (0, 0) and layer.stride == (1, 1)
        original = noise.clamp(-5., 5.)
        if margin:
            original = original[..., margin:-margin, margin:-margin]
        torch.testing.assert_close(captured[index][:, -1:], original, rtol=0, atol=0)
        margin += layer.dilation[0] * (layer.kernel_size[0] // 2)
    assert output.shape == (2, 1, 25 - GENERATOR_SHRINK, 29 - GENERATOR_SHRINK)


@pytest.mark.parametrize("model_class", [Z0Generator, InferenceZ0Generator])
def test_dense_17_by_17_support_with_no_spatial_or_batch_leakage(model_class):
    model = positive_model(model_class)
    noise = torch.full((2, 1, 25, 27), 0.1, dtype=torch.double, requires_grad=True)
    selected = model(noise)[0, 0, 3, 4]
    gradient = torch.autograd.grad(selected, noise)[0]
    expected_support = torch.zeros_like(noise, dtype=torch.bool)
    expected_support[0, 0, 3:20, 4:21] = True
    assert torch.equal(gradient != 0, expected_support)
    assert (gradient[expected_support] > 0).all()
    # Independently verify invariance, rather than relying only on local derivatives.
    changed = noise.detach().clone()
    changed[~expected_support] = -0.2
    with torch.no_grad():
        torch.testing.assert_close(model(changed)[0, 0, 3, 4], selected.detach(), rtol=0, atol=0)


@pytest.mark.parametrize("model_class", [Z0Generator, InferenceZ0Generator])
def test_crop_matches_full_field(model_class):
    model = model_class().eval()
    noise = torch.randn(1, 1, 39, 43)
    with torch.inference_mode():
        torch.testing.assert_close(model(noise[..., 2:35, 3:40]), model(noise)[..., 2:19, 3:24])


def test_new_checkpoint_loads_into_inference_with_matching_outputs(tmp_path):
    torch.manual_seed(42)
    training = Z0Generator().eval()
    path = tmp_path / "generator.safetensors"
    save_file(training.state_dict(), path, metadata={"stats": json.dumps(asdict(training.stats)), "normalization": json.dumps(asdict(training.normalization))})
    inference = load_z0(path)
    with torch.inference_mode():
        for shape in ((1, 1, 17, 17), (2, 1, 32, 35)):
            noise = torch.randn(shape)
            torch.testing.assert_close(inference(noise), training(noise), rtol=0, atol=0)
