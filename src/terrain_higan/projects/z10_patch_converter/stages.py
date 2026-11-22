"""Converter optimization and TensorBoard diagnostics."""
from dataclasses import dataclass, field

from matplotlib.figure import Figure
import numpy as np
import torch


def dct_heatmap(actual, target):
    """Compare all 99 log-magnitude means in one figure, masking DC."""
    grids = []
    for values in (target, actual, actual - target):
        grid = np.full(100, np.nan)
        grid[1:] = values.detach().cpu().numpy()
        grids.append(np.ma.masked_invalid(grid.reshape(10, 10)))
    low = min(float(grid.min()) for grid in grids[:2])
    high = max(float(grid.max()) for grid in grids[:2])
    if high == low:
        low, high = low - 0.5, high + 0.5
    error_extent = max(float(np.abs(grids[2]).max()), 1e-6)
    figure = Figure(figsize=(15, 5), constrained_layout=True)
    axes = figure.subplots(1, 3)
    for index, (ax, grid, title) in enumerate(zip(axes, grids, ("Target", "Actual", "Error: actual − target"))):
        image = ax.imshow(grid, origin="upper", interpolation="nearest",
                          cmap="coolwarm" if index == 2 else "viridis",
                          vmin=-error_extent if index == 2 else low,
                          vmax=error_extent if index == 2 else high)
        ax.text(0, 0, "DC", ha="center", va="center", fontsize=7)
        ax.set(title=title, xlabel="Horizontal frequency", ylabel="Vertical frequency",
               xticks=range(10), yticks=range(10))
        if index == 1:
            figure.colorbar(image, ax=list(axes[:2]), label="Mean log(hypot(DCT, epsilon))")
        elif index == 2:
            figure.colorbar(image, ax=ax, label="Log-magnitude error")
    figure.suptitle("Smoothed batch-mean DCT log magnitudes — DC excluded")
    return figure


def patch_comparison_figure(inputs, outputs, normalization):
    """Compare physical changes and amplitude-independent shape per patch."""
    count = min(6, len(inputs))
    inputs = inputs[:count, 0].detach().double().cpu().numpy()
    outputs = outputs[:count, 0].detach().double().cpu().numpy()
    std_m = normalization["std_m"]
    figure = Figure(figsize=(18, 2.8 * count), dpi=120, constrained_layout=True)
    axes = figure.subplots(count, 6, squeeze=False)
    titles = ("Input height", "Output height", "Output − input",
              "Input structure", "Output structure", "Structure change")
    for row, (original, generated) in enumerate(zip(inputs, outputs)):
        x = (original - original.mean()) * std_m
        y = (generated - generated.mean()) * std_m
        difference = (generated - original) * std_m
        input_std, output_std = float(x.std()), float(y.std())
        input_shape = x / (input_std if input_std > 0 else 1.0)
        output_shape = y / (output_std if output_std > 0 else 1.0)
        shape_difference = output_shape - input_shape
        height_extent = max(float(np.abs(x).max()), float(np.abs(y).max())) or 1.0
        change_extent = float(np.abs(difference).max()) or 1.0
        shape_extent = max(float(np.abs(input_shape).max()), float(np.abs(output_shape).max())) or 1.0
        shape_change_extent = max(1.0, float(np.abs(shape_difference).max()))
        panels = (x, y, difference, input_shape, output_shape, shape_difference)
        extents = (height_extent, height_extent, change_extent, shape_extent, shape_extent, shape_change_extent)
        images = []
        for col, (values, extent) in enumerate(zip(panels, extents)):
            ax = axes[row, col]
            images.append(ax.imshow(values, cmap="RdBu_r", vmin=-extent, vmax=extent,
                                     interpolation="nearest", origin="upper"))
            ax.set(xticks=(0, 5, 9), yticks=(0, 5, 9))
            ax.tick_params(labelsize=6)
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
        mean_m = original.mean() * std_m + normalization["mean_m"]
        axes[row, 0].set_ylabel(f"Patch {row + 1}\nmean {mean_m:.4g} m", fontsize=9)
        ratio = output_std / input_std if input_std > 0 else float("nan")
        correlation = float((input_shape * output_shape).mean()) if input_std > 0 and output_std > 0 else float("nan")
        correlation_text = f"correlation {correlation:.3f}" if np.isfinite(correlation) else "correlation undefined (flat)"
        captions = (f"std {input_std:.3g} m", f"std {output_std:.3g} m; ratio {ratio:.3g}",
                    f"RMSE {np.sqrt(np.mean(difference**2)):.3g} m\nmean change {difference.mean():.3g} m",
                    "divided by input std", correlation_text,
                    f"shape RMSE {np.sqrt(np.mean(shape_difference**2)):.3g}")
        for ax, caption in zip(axes[row], captions):
            ax.set_xlabel(caption, fontsize=8)
        figure.colorbar(images[0], ax=list(axes[row, :2]), label="Height relative to patch mean (m)", shrink=0.8)
        figure.colorbar(images[2], ax=axes[row, 2], label="Change (m)", shrink=0.8)
        figure.colorbar(images[3], ax=list(axes[row, 3:5]), label="Per-patch std units", shrink=0.8)
        figure.colorbar(images[5], ax=axes[row, 5], label="Change in std units", shrink=0.8)
    figure.suptitle("Patch comparison — physical amplitudes and local structure\n"
                   "Each row has its own labeled scales. Structure views divide input/output by their own std; "
                   "all views use the same pixels, without smoothing.", fontsize=12)
    return figure


@dataclass
class StepData:
    candidate_patches: torch.Tensor = field(init=False)
    real_patches: torch.Tensor = field(init=False)
    generated_patches: torch.Tensor = field(init=False)
    actual_log_means: torch.Tensor = field(init=False)
    metrics: dict = field(default_factory=dict)


class TrainStage:
    def __init__(self, model, criterion, optimizer, difference_weight, max_grad_norm=1.0):
        self.model, self.criterion, self.optimizer = model, criterion, optimizer
        self.difference_weight = difference_weight
        self.max_grad_norm = max_grad_norm

    def run(self, context):
        data = context.step_data
        self.optimizer.zero_grad(set_to_none=True)
        generated, difference_loss = self.model(data.real_patches)
        dct_loss, actual = self.criterion(generated)
        total = dct_loss + self.difference_weight * difference_loss
        if not torch.isfinite(total):
            raise FloatingPointError(f"Nonfinite converter loss at step {context.step_number}")
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm,
                                                  error_if_nonfinite=True)
        self.optimizer.step()
        data.generated_patches = generated.detach()
        data.actual_log_means = actual.detach()
        data.metrics = {
            "loss/total": total.detach(), "loss/dct": dct_loss.detach(),
            "loss/difference": difference_loss.detach(),
            "loss/weighted_difference": self.difference_weight * difference_loss.detach(),
            "gradient/norm_before_clipping": grad_norm.detach(),
            "patch/mean_error": (generated.mean((-2, -1)) - data.real_patches.mean((-2, -1))).abs().max().detach(),
            "patch/output_std": generated.std(dim=(-2, -1), correction=0).mean().detach(),
        }


class LogStage:
    def __init__(self, criterion, writer, config, normalization):
        self.criterion, self.writer, self.config = criterion, writer, config
        self.normalization = normalization

    @torch.no_grad()
    def run(self, context):
        step, data = context.step_number, context.step_data
        if step == 1 or step % self.config.log_every_steps == 0:
            for name, value in data.metrics.items():
                self.writer.add_scalar(name, value.item(), step)
        if step % self.config.image_every_steps == 0:
            self.writer.add_figure("dct/log_magnitude_heatmap",
                                   dct_heatmap(data.actual_log_means, self.criterion.target), step, close=True)
        if step == 1 or step % self.config.image_every_steps == 0:
            self.writer.add_figure("images/patch_comparison",
                                   patch_comparison_figure(data.real_patches, data.generated_patches,
                                                           self.normalization), step, close=True)
