"""Paired terrain previews with real-derived contrast shared across each row."""
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from terrain_higan.projects.stochastic_patch_refiner.models import expand_parent, patch_std


@torch.no_grad()
def comparison_values(parent, real, first, second, *, parent_std=None):
    """Keep generated amplitudes visible against fixed real-reference scales."""
    base, real, first, second = [value.detach().cpu().double() for value in
                                 (expand_parent(parent), real, first, second)]
    candidates = torch.stack((base, real, first, second), dim=1)
    mean = real.mean((2, 3), keepdim=True)
    local_span = (real - mean).abs().amax((2, 3), keepdim=True)
    residual_span = (real - base).abs().amax((2, 3), keepdim=True)
    # A target may have no residual detail despite a nonflat parent. Use that
    # parent's std as the display fallback, independent of generated amplitudes.
    fallback = (patch_std(parent.detach().cpu().double()) if parent_std is None
                else parent_std.detach().cpu().double())
    local_span = torch.where(local_span > 0, local_span, fallback)
    residual_span = torch.where(residual_span > 0, residual_span, fallback)
    return dict(
        local=(candidates - mean[:, None]) / local_span[:, None],
        residual=(candidates[:, 1:] - base[:, None]) / residual_span[:, None],
        mean=mean.flatten(), local_span=local_span.flatten(), residual_span=residual_span.flatten(),
    )


def comparison_images(parent, real, first, second, *, normalization, parent_std=None, critic_scores=None):
    """Render local elevations and signed detail with scales labeled in meters."""
    values = comparison_values(parent, real, first, second, parent_std=parent_std)
    scores = critic_scores.detach().cpu().tolist() if critic_scores is not None else None
    images = {}
    for name, key, titles, cmap in (
        ("local_comparison", "local", ("Parent (nearest)", "Real", "Generated A", "Generated B"), "gray"),
        ("residual_comparison", "residual", ("Real residual", "Generated A residual", "Generated B residual"), "RdBu_r"),
    ):
        rows = len(real)
        figure = Figure(figsize=(9, 1.65 * rows + 0.6), dpi=100, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(rows, len(titles), squeeze=False)
        for row in range(rows):
            for column, title in enumerate(titles):
                axis = axes[row, column]
                axis.imshow(values[key][row, column, 0].numpy(), cmap=cmap,
                            vmin=-1, vmax=1, interpolation="nearest")
                axis.set_xticks([])
                axis.set_yticks([])
                if row == 0:
                    axis.set_title(title, fontsize=10)
                score_column = column - (key == "local")
                if scores is not None and score_column >= 0:
                    axis.set_xlabel(f"Critic {scores[row][score_column]:+.3g}", fontsize=9)
            mean_m = values["mean"][row].item() * normalization["std_m"] + normalization["mean_m"]
            span_m = values[f"{key}_span"][row].item() * normalization["std_m"]
            axes[row, 0].set_ylabel(f"Mean {mean_m:.1f} m\nRange ±{span_m:.3g} m",
                                     rotation=0, ha="right", va="center", fontsize=9)
        title = ("Local elevation: black = low, white = high" if key == "local" else
                 "Detail above parent: blue = negative, white = zero, red = positive")
        figure.suptitle(f"{title}\nShared real-derived scale within each row; values beyond range saturate", fontsize=10)
        canvas.draw()
        rgb = np.asarray(canvas.buffer_rgba())[..., :3].copy()
        images[name] = torch.from_numpy(rgb).permute(2, 0, 1)
        figure.clear()
    return images
