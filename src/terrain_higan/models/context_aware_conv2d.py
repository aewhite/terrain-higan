import torch
import torch.nn as nn

class ContextAwareConv2d(nn.Module):
    """Spatial features fused by a 1×1 conv and activation (ReLU by default)."""
    def __init__(self, in_channels, out_channels, context_channels, kernel_size, stride=1, groups=1, dilation=1,
                 *, activation=nn.ReLU):
        super(ContextAwareConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, groups=groups, dilation=dilation)
        self.linear = nn.Conv2d(out_channels + context_channels, out_channels, kernel_size=1)
        self.activation = activation()
        self.conv.no_auto_init = True
        self.linear.no_auto_init = True

    def forward(self, x, context=None):
        x = self.conv(x)
        context = context[:, :, None, None].expand(-1, -1, *x.shape[-2:])
        return self.activation(self.linear(torch.cat((x, context), dim=1)))
