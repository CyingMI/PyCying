import torch
import torch.nn as nn
from .. import functional as F

class BaseSpeConv(nn.Module):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.opt_size = opt_size
        self.opt_weight = nn.Parameter(torch.zeros([out_channels, in_channels, *self.opt_size, 2]), requires_grad=True)

    def _get_conv_function(self):
        raise NotImplementedError

    def forward(self, input):
        opt_weight = torch.view_as_complex(self.opt_weight)
        return self._get_conv_function()(input, opt_weight)


class SpeConv1d(BaseSpeConv):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__(in_channels, out_channels, opt_size)

    def _get_conv_function(self):
        return F.spe_conv1d


class SpeConv2d(BaseSpeConv):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__(in_channels, out_channels, opt_size)

    def _get_conv_function(self):
        return F.spe_conv2d


class SpeConv3d(BaseSpeConv):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__(in_channels, out_channels, opt_size)

    def _get_conv_function(self):
        return F.spe_conv3d