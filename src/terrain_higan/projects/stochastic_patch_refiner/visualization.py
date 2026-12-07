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
    references = ("Real", "Generated A", "Generated B")
    return _render_comparisons(values, references, normalization, scale_source="real", critic_scores=critic_scores)


@torch.no_grad()
def main_comparison_images(parent, predecessor, fabdem, first, second, *, normalization, fabdem_weight):
    """Compare fixed parents, the active teachers, and two student refinements."""
    parent = parent.detach().cpu().double()
    base = expand_parent(parent)
    targets = torch.stack((predecessor, fabdem), dim=1).detach().cpu().double()
    students = torch.stack((first, second), dim=1).detach().cpu().double()
    weight = fabdem_weight.detach().cpu()
    active = torch.stack((weight < 1, weight > 0), dim=1)
    displayed = torch.cat((targets, students), dim=1)
    mean = parent.mean((2, 3), keepdim=True)

    def teacher_span(offset):
        span = (targets - offset[:, None]).abs().flatten(2).amax(dim=2).masked_fill(~active, 0).amax(dim=1)
        fallback = patch_std(parent).flatten()
        return torch.where(span > 0, span, fallback)

    local_span, residual_span = teacher_span(mean), teacher_span(base)
    # Exactly flat generated parents have no elevation or residual display range.
    local_scale = torch.where(local_span > 0, local_span, 1).view(-1, 1, 1, 1, 1)
    residual_scale = torch.where(residual_span > 0, residual_span, 1).view(-1, 1, 1, 1, 1)
    values = dict(
        local=(torch.cat((base[:, None], displayed), dim=1) - mean[:, None]) / local_scale,
        residual=(displayed - base[:, None]) / residual_scale,
        mean=mean.flatten(), local_span=local_span, residual_span=residual_span,
    )
    references = ("Predecessor teacher", "FABDEM teacher", "Generated A", "Generated B")
    return _render_comparisons(values, references, normalization, scale_source="teacher",
                               fabdem_weight=weight.tolist(), active_teachers=active.tolist())


def _render_comparisons(values, references, normalization, *, scale_source, critic_scores=None,
                        fabdem_weight=None, active_teachers=None):
    scores = critic_scores.detach().cpu().tolist() if critic_scores is not None else None
    images = {}
    for name, key, titles, cmap in (
        ("local_comparison", "local", ("Parent (nearest)", *references), "gray"),
        ("residual_comparison", "residual", tuple(f"{title} residual" for title in references), "RdBu_r"),
    ):
        rows = len(values["mean"])
        figure = Figure(figsize=(11 if len(references) == 4 else 9, 1.65 * rows + 0.6), dpi=100, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(rows, len(titles), squeeze=False)
        for row in range(rows):
            for column, title in enumerate(titles):
                axis = axes[row, column]
                score_column = column - (key == "local")
                inactive = active_teachers is not None and 0 <= score_column < 2 and not active_teachers[row][score_column]
                if inactive:
                    axis.set_facecolor("#f3f3f3")
                    axis.text(0.5, 0.5, "Weight 0", transform=axis.transAxes,
                              ha="center", va="center", fontsize=9, color="#666666")
                    axis.set_box_aspect(1)
                else:
                    axis.imshow(values[key][row, column, 0].numpy(), cmap=cmap,
                                vmin=-1, vmax=1, interpolation="nearest")
                axis.set_xticks([])
                axis.set_yticks([])
                if row == 0:
                    axis.set_title(title, fontsize=10)
                if scores is not None and score_column >= 0:
                    axis.set_xlabel(f"Critic {scores[row][score_column]:+.3g}", fontsize=9)
            mean_m = values["mean"][row].item() * normalization["std_m"] + normalization["mean_m"]
            span_m = values[f"{key}_span"][row].item() * normalization["std_m"]
            label = f"Mean {mean_m:.1f} m\nRange ±{span_m:.3g} m"
            if fabdem_weight is not None:
                label += f"\nFABDEM {fabdem_weight[row]:.1%}"
            axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
        title = ("Local elevation: black = low, white = high" if key == "local" else
                 "Detail above parent: blue = negative, white = zero, red = positive")
        figure.suptitle(f"{title}\nShared {scale_source}-derived scale within each row; values beyond range saturate", fontsize=10)
        canvas.draw()
        rgb = np.asarray(canvas.buffer_rgba())[..., :3].copy()
        images[name] = torch.from_numpy(rgb).permute(2, 0, 1)
        figure.clear()
    return images
