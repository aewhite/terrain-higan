"""Labeled comparison panels and local-contrast views of selected terrain patches."""
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


@torch.no_grad()
def normalized_patch_values(patches):
    """Expose patch shape using its own mean/std; flat patches stay neutral."""
    patches = patches.detach().cpu().double()
    mean = patches.mean((2, 3), keepdim=True)
    std = patches.std((2, 3), correction=0, keepdim=True)
    scale = torch.where(std > 0, std, torch.ones_like(std))
    return 2 * torch.asinh((patches - mean) / scale), mean.flatten(), std.flatten()


def paired_grid(*populations, titles, signed=False, row_labels=None, display_range=3., scale_caption=None):
    """Render each row with a shared fixed range; titles identify the columns."""
    rows, columns = len(populations[0]), len(populations)
    width = 2.7 * columns + (1.6 if row_labels is not None else 0)
    figure = Figure(figsize=(width, max(2.3, 1.7 * rows + 0.5)), dpi=100, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False)
    arrays = [population.detach().cpu().numpy() for population in populations]
    for row in range(rows):
        for column in range(columns):
            axis = axes[row, column]
            axis.imshow(arrays[column][row, 0], cmap="RdBu_r" if signed else "gray",
                        vmin=-display_range, vmax=display_range, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(titles[column], fontsize=10)
        if row_labels is not None:
            axes[row, 0].set_ylabel(row_labels[row], rotation=0, ha="right", va="center", fontsize=9)
    legend = "Blue: below parent | White: zero | Red: above parent" if signed else "Black: lower | White: higher"
    caption = scale_caption or f"Display range: {-display_range:g} to {display_range:g}"
    figure.suptitle(f"{legend}\n{caption}", fontsize=9)
    canvas.draw()
    image = torch.from_numpy(np.asarray(canvas.buffer_rgba())[..., :3].copy()).permute(2, 0, 1)
    figure.clear()
    return image


@torch.no_grad()
def comparison_values(reference, generated, *, center):
    """Use each reference's linear contrast for both panels, preserving amplitude."""
    patches = torch.stack((reference.detach().cpu().double(), generated.detach().cpu().double()), dim=1)
    stds = patches.std((3, 4), correction=0).flatten(1)
    values = patches - patches.mean((3, 4), keepdim=True) if center else patches
    reference_span = values[:, 0].abs().amax((2, 3), keepdim=True)
    generated_span = values[:, 1].abs().amax((2, 3), keepdim=True)
    # If the reference is exactly flat, show any generated variation against
    # its own labeled range. An entirely flat pair remains neutral.
    span = torch.where(reference_span > 0, reference_span, generated_span)
    divisor = torch.where(span > 0, span, torch.ones_like(span))
    return dict(values=values / divisor[:, None], span=span.flatten(), stds=stds,
                reference_flat=reference_span.flatten() == 0)


def comparison_image(reference, generated, *, titles, normalization, signed=False):
    values = comparison_values(reference, generated, center=not signed)
    labels = []
    for span, stds, flat in zip(values["span"], values["stds"], values["reference_flat"]):
        source = "Gen" if flat else "Ref"
        meters = normalization["std_m"]
        labels.append(f"{source} range ±{span.item() * meters:.3g} m\n"
                      f"Ref std {stds[0].item() * meters:.3g} m\n"
                      f"Gen std {stds[1].item() * meters:.3g} m")
    return paired_grid(values["values"][:, 0], values["values"][:, 1], titles=titles, signed=signed,
                       row_labels=labels, display_range=1.,
                       scale_caption="Shared reference range per row; excess values saturate\n"
                                     "Flat reference: use generated range")


def normalized_patch_image(patches, *, normalization):
    values, means, stds = normalized_patch_values(patches)
    labels = [f"Mean {mean.item() * normalization['std_m'] + normalization['mean_m']:.1f} m\n"
              f"Std {std.item() * normalization['std_m']:.3g} m" for mean, std in zip(means, stds)]
    return paired_grid(values, titles=("Selected generated patch (10×10)\n2 × asinh((height − mean) / std)",),
                       row_labels=labels)
