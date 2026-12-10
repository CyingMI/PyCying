'''
Operator Convolutional Layers
'''
import torch
import torch.nn as nn
from .. import functional as F


class BaseSpaConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = self._modify_kernel_size(kernel_size)
        self.merge_channels = self._get_merge_channels()
        self.opt_weight = nn.Parameter(torch.zeros([in_channels, 1, *self.kernel_size]), requires_grad=True)

    def _modify_kernel_size(self, size):
        raise NotImplementedError

    def _get_merge_channels(self):
        raise NotImplementedError
    
    def _get_conv_function(self):
        raise NotImplementedError
    
    def forward(self, input):
        conv_res = self._get_conv_function()(input, self.opt_weight)
        return self.merge_channels(conv_res)


class SpaConv1d(BaseSpaConv):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)

    def _modify_kernel_size(self, size):
        if isinstance(size, int):
            return (size,)
        elif isinstance(size, tuple) and len(size)==1:
            return size
        else:
            raise ValueError('The parameter "kernel_size" does not match the current dimension.')

    def _get_merge_channels(self):
        return nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            bias=False
        )
    
    def _get_conv_function(self):
        return F.spa_conv1d


class SpaConv2d(BaseSpaConv):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)

    def _modify_kernel_size(self, size):
        if isinstance(size, int):
            return (size,)*2
        elif isinstance(size, tuple) and len(size)==2:
            return size
        else:
            raise ValueError('The parameter "kernel_size" does not match the current dimension.')

    def _get_merge_channels(self):
        return nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            bias=False
        )

    def _get_conv_function(self):
        return F.spa_conv2d


class SpaConv3d(BaseSpaConv):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)

    def _modify_kernel_size(self, size):
        if isinstance(size, int):
            return (size,)*3
        elif isinstance(size, tuple) and len(size)==3:
            return size
        else:
            raise ValueError('The parameter "kernel_size" does not match the current dimension.')

    def _get_merge_channels(self):
        return nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            bias=False
        )

    def _get_conv_function(self):
        return F.spa_conv3d