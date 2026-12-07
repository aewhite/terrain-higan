"""TensorBoard charts for the router's held-out predictions."""

import numpy as np


def weight_by_elevation_figure(elevations, probabilities, labels):
    from matplotlib.figure import Figure

    low, high = elevations.min(), elevations.max()
    if low == high:
        low, high = low - 0.5, high + 0.5
    elevation_edges = np.linspace(low, high, 33)
    weight_edges = np.linspace(0, 1, 21)

    figure = Figure(figsize=(10, 5), layout="constrained")
    axes = figure.subplots(2, 2, sharex=True, sharey="row", height_ratios=(3, 1))
    for column, (name, label) in enumerate((("FABDEM", 1), ("Generated", 0))):
        mask = labels == label
        counts, _, _ = np.histogram2d(elevations[mask], probabilities[mask],
                                      bins=(elevation_edges, weight_edges))
        totals = counts.sum(axis=1)
        percentages = 100 * counts / np.maximum(totals[:, None], 1)
        frequency = np.ma.masked_where(counts.T == 0, percentages.T)

        weights, samples = axes[:, column]
        image = weights.pcolormesh(elevation_edges, weight_edges, frequency, vmin=0, vmax=100, cmap="viridis")
        weights.set_title(name)
        weights.set_ylim(0, 1)
        samples.stairs(totals, elevation_edges, color="#206e82")
        samples.set_xlabel("Mean parent elevation (m)")
        samples.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("FABDEM weight")
    axes[1, 0].set_ylabel("Patches")
    figure.colorbar(image, ax=axes[0, :].tolist(), label="Patches in elevation bin (%)")
    return figure
