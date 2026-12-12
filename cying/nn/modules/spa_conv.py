'''
Operator Convolutional Layers
'''
import torch.nn as nn


class BaseSpaConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_opt = self._get_conv_opt()

    def _get_conv_opt(self):
        raise NotImplementedError

    def forward(self, input):
        return self.conv_opt(input)


class SpaConv1d(BaseSpaConv):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)

    def _get_conv_opt(self):
        return nn.Sequential(
            nn.Conv1d(
                in_channels=self.in_channels,
                out_channels=self.in_channels,
                kernel_size=self.kernel_size,
                padding=(self.kernel_size-1)//2,
                groups=self.in_channels,
                bias=False
            ),
            nn.Conv1d(
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_size=1,
                bias=False
            ),
        )


class SpaConv2d(BaseSpaConv):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)

    def _get_conv_opt(self):
        return nn.Sequential(
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=self.in_channels,
                kernel_size=self.kernel_size,
                padding=(self.kernel_size-1)//2,
                groups=self.in_channels,
                bias=False
            ),
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_size=1,
                bias=False
            ),
        )


class SpaConv3d(BaseSpaConv):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)

    def _get_conv_opt(self):
        return nn.Sequential(
            nn.Conv3d(
                in_channels=self.in_channels,
                out_channels=self.in_channels,
                kernel_size=self.kernel_size,
                padding=(self.kernel_size-1)//2,
                groups=self.in_channels,
                bias=False
            ),
            nn.Conv3d(
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                kernel_size=1,
                bias=False
            ),
        )