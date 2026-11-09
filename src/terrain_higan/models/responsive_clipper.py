"""Hard bounds with surrogate gradients that let saturated predictions move inward."""

import torch
import torch.nn as nn

class ResponsiveClipperFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, min_value, max_value):
        result = torch.clip(x, min_value, max_value)
        dyp_mask = x >= min_value
        dyn_mask = x <= max_value
        ctx.save_for_backward(dyn_mask, dyp_mask)
        return result

    @staticmethod
    def backward(ctx, dy):
        dyn_mask, dyp_mask = ctx.saved_tensors
        dy_mask = (dy > 0.0) * dyp_mask + (dy < 0.0) * dyn_mask
        dy = dy * dy_mask
        return dy, None, None


def responsive_clip(x, min_value=float('-inf'), max_value=float('inf')):
    if torch.jit.is_tracing():
        return torch.clip(x, min_value, max_value)
    return ResponsiveClipperFunction.apply(x, min_value, max_value)


class ResponsiveClipper(nn.Module):
    """Fixed dataset-calibrated bounds, carried with the model as buffers."""

    def __init__(self, min_value=float('-inf'), max_value=float('inf'), *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("min_x", torch.tensor(float(min_value)))
        self.register_buffer("max_x", torch.tensor(float(max_value)))

    def ordered_bounds(self):
        return self.min_x, self.max_x

    def forward(self, x):
        return responsive_clip(x, self.min_x, self.max_x)
