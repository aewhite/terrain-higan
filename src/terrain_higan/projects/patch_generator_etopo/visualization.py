"""Show local patch structure with its removed elevation statistics."""

import math

import torch
from matplotlib.figure import Figure

from terrain_higan.dataset_stats import load_elevation_normalization


@torch.no_grad()
def make_normalized_patch_figure(
    patches: torch.Tensor, *, max_images: int = 16, n_cols: int | None = None,
) -> Figure:
    """Display per-patch z-scores and annotate the original mean/std in meters."""
    patches = patches[:max_images, 0].detach().cpu()
    means = patches.mean(dim=(1, 2), keepdim=True)
    stds = patches.std(dim=(1, 2), correction=0, keepdim=True)
    normalized = (patches - means) / torch.where(stds > 0, stds, torch.ones_like(stds))
    elevation = load_elevation_normalization()
    means_m = means.flatten() * elevation.std_m + elevation.mean_m
    stds_m = stds.flatten() * elevation.std_m

    count = len(patches)
    n_cols = math.ceil(math.sqrt(count)) if n_cols is None else n_cols
    n_rows = math.ceil(count / n_cols)
    figure = Figure(figsize=(2.4 * n_cols, 2.8 * n_rows), layout="constrained")
    axes = figure.subplots(n_rows, n_cols, squeeze=False)
    for index, axis in enumerate(axes.flat):
        axis.set_axis_off()
        if index < count:
            image = axis.imshow(normalized[index].numpy(), cmap="RdBu_r", vmin=-3, vmax=3,
                                interpolation="nearest")
            axis.set_title(f"mean = {means_m[index].item():.1f} m\nstd = {stds_m[index].item():.3g} m", fontsize=10)
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, ticks=[-3, 0, 3],
                    label="Height relative to patch mean (standard deviations)")
    return figure
