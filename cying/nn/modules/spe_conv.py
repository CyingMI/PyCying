import torch
import torch.nn as nn
from .. import functional as F

class BaseSpeConv(nn.Module):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.opt_size = opt_size
        self.merge_channels = self._get_merge_channels()
        self.opt_weight = nn.Parameter(torch.zeros([in_channels, *self.opt_size, 2]), requires_grad=True)

    def _get_conv_function(self):
        raise NotImplementedError

    def _get_merge_channels(self):
        raise NotImplementedError

    def forward(self, input):
        opt_weight = torch.view_as_complex(self.opt_weight)
        conv_res = self._get_conv_function()(input, opt_weight)
        return self.merge_channels(conv_res)


class SpeConv1d(BaseSpeConv):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__(in_channels, out_channels, opt_size)

    def _get_conv_function(self):
        return F.spe_conv1d

    def _get_merge_channels(self):
        return nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            bias=False
        )


class SpeConv2d(BaseSpeConv):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__(in_channels, out_channels, opt_size)

    def _get_conv_function(self):
        return F.spe_conv2d

    def _get_merge_channels(self):
        return nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            bias=False
        )

class SpeConv3d(BaseSpeConv):
    def __init__(self, in_channels, out_channels, opt_size):
        super().__init__(in_channels, out_channels, opt_size)

    def _get_conv_function(self):
        return F.spe_conv3d

    def _get_merge_channels(self):
        return nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            bias=False
        )