from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_GRID_SIZE = 4096

def fit_patch_mean_pdf(
    patch_means: torch.Tensor, *, grid_size: int = DEFAULT_GRID_SIZE,
) -> torch.Tensor:
    """Return a 2xN tensor containing a Gaussian-smoothed empirical PDF."""
    samples = patch_means.detach().flatten()
    sample_count = samples.numel()
    if not sample_count or grid_size < 2:
        raise ValueError("PDF fitting needs at least one sample and two grid points")
    stddev = samples.std(correction=0)
    bandwidth = torch.where(
        stddev > 0, stddev * sample_count ** (-0.2), torch.ones_like(stddev),
    )
    minimum, maximum = torch.aminmax(samples)
    minimum = minimum - 4.0 * bandwidth
    maximum = maximum + 4.0 * bandwidth
    grid_step = (maximum - minimum) / grid_size
    grid = minimum + (
        torch.arange(grid_size, device=samples.device, dtype=samples.dtype) + 0.5
    ) * grid_step
    bin_indices = ((samples - minimum) / grid_step).long().clamp(0, grid_size - 1)
    counts = torch.bincount(bin_indices, minlength=grid_size).to(samples.dtype)
    density = counts / (sample_count * grid_step)
    kernel_radius = max(1, int(torch.ceil(4.0 * bandwidth / grid_step).item()))
    kernel_positions = torch.arange(
        -kernel_radius, kernel_radius + 1, device=samples.device, dtype=samples.dtype,
    ) * grid_step
    kernel = torch.exp(-0.5 * (kernel_positions / bandwidth).square())
    kernel /= kernel.sum()
    density = F.conv1d(
        density.view(1, 1, -1), kernel.view(1, 1, -1), padding=kernel_radius,
    ).flatten()
    density /= density.sum() * grid_step
    return torch.stack((grid, density))


def save_patch_mean_pdf(pdf: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pdf.cpu(), path)


def load_patch_mean_pdf(path: Path, *, device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.load(path, map_location=device, weights_only=True)
