"""Show patch mean elevation and small terrain deviations in separate colors.

Terrain-colored previews lose local contrast at high zoom levels. These companion
views encode the mean in red and signed asinh-normalized deviations in green,
using the same fixed scales for real and generated patches at each level.
"""
import torch

from terrain_higan.etopo.normalization import denormalize_elevation
from terrain_higan.visualization.grids import _make_grid
from terrain_higan.visualization.terrain import DEFAULT_MAX_ELEV_M, DEFAULT_MIN_ELEV_M

DELTA_DISPLAY_LIMIT = 5.0


@torch.no_grad()
def mean_delta_colors(patches: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    """Return RGB patches: red=mean elevation, green=normalized delta, blue=0.

    Inputs use universal normalized elevations. Red is constant within a patch
    and spans the shared terrain palette's meter range. Green maps asinh deltas
    from [-5, 5] to [0, 1], with 0.5 at the mean. Clipping is display-only.
    """
    means = patches.mean(dim=(2, 3), keepdim=True)
    mean_meters = denormalize_elevation(means)
    red = ((mean_meters - DEFAULT_MIN_ELEV_M) / (DEFAULT_MAX_ELEV_M - DEFAULT_MIN_ELEV_M)).clamp(0, 1)
    normalized_delta = torch.asinh((patches - means) / divisor)
    green = ((normalized_delta + DELTA_DISPLAY_LIMIT) / (2 * DELTA_DISPLAY_LIMIT)).clamp(0, 1)
    return torch.cat((red.expand_as(patches), green, torch.zeros_like(patches)), dim=1)


def make_mean_delta_image_grid(
    patches: torch.Tensor, divisor: torch.Tensor, *, max_images: int = 16, upscale_factor: int = 4,
    n_cols: int | None = None,
) -> torch.Tensor:
    """Use the same tile order, layout, and spacing as the terrain previews."""
    return _make_grid(
        patches.detach(), min(len(patches), max_images), n_cols, upscale_factor, 4,
        lambda batch: mean_delta_colors(batch, divisor),
    )
