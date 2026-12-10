import torch
import torch.nn as nn
import torch.nn.functional as F
from .spa_attention import SpaAttention
from .spa_conv import SpaConv1d, SpaConv2d, SpaConv3d
from .spe_conv import SpeConv1d, SpeConv2d, SpeConv3d

class BaseOperatorLayer(nn.Module):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, att_residual=False):
        super().__init__()
        self.size = size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.history_channels = history_channels
        self.hidden_width = hidden_width
        self.spe_opt_size = spe_opt_size
        self.spa_opt_size = spa_opt_size
        self.num_heads = num_heads
        self.d_head = d_head
        self.att_residual = att_residual

        self.spa_attention = SpaAttention(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            num_heads=self.num_heads,
            d_head=self.d_head
        ) if self.num_heads is not None and self.d_head is not None else None
        self.query_residual = nn.Parameter(torch.zeros(out_channels), requires_grad=att_residual)
        self.local_residual = self._create_local_residual()
        self.nonlinear_opts = self._create_nonlinear_opts()
        self.spectral_opts = self._create_spectral_opts()
        self.spatial_opts = self._create_spatial_opts()
        self.history_skip = self._create_history_skip()

    def _nonlocal_residual(self, history):
        history_skips = []
        history_scores = []
        for skip, hist in zip(self.history_channels, history):
            if skip > 0:
                history_skips.append(self.history_skip[len(history_skips)](self._interpolate(hist)))
                history_scores.append(torch.einsum('B d, d -> B', history_skips[-1].mean(dim=[-2,-1]), self.query_residual))
        history_opts = torch.einsum(
            'B C W H N, B N -> B C W H',
            torch.stack(history_skips, dim=-1),
            torch.stack(history_scores, dim=-1).softmax(dim=-1)
        ) if len(history_skips) > 0 else 0
        return history_opts + self.local_residual(self._interpolate(history[-1]))

    def forward(self, history):
        nonlinear_opts = self.nonlinear_opts(history[-1])
        spe_conv_opts = self.spectral_opts(history[-1]) if self.spectral_opts is not None else 0
        spa_conv_opts = self.spatial_opts(history[-1]) if self.spatial_opts is not None else 0
        spa_attention_opts = self.spa_attention(history[-1]) if self.spa_attention is not None else 0
        history_opts = self._nonlocal_residual(history)
        outputs = nonlinear_opts + spe_conv_opts + spa_conv_opts + spa_attention_opts
        outputs = self._interpolate(outputs) + history_opts
        return outputs

    def _interpolate(self, input):
        raise NotImplementedError

    def _create_batch_norm(self):
        raise NotImplementedError

    def _create_local_residual(self):
        raise NotImplementedError
    
    def _create_nonlinear_opts(self):
        raise NotImplementedError
    
    def _create_spectral_opts(self):
        raise NotImplementedError

    def _create_spatial_opts(self):
        raise NotImplementedError

    def _create_history_skip(self):
        raise NotImplementedError


class OperatorLayer1d(BaseOperatorLayer):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, att_residual=False):
        super().__init__(size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size, spa_opt_size, num_heads, d_head, att_residual)

    def _interpolate(self, input):
        return input if input.shape[-1:] == self.size else F.interpolate(input, size=self.size, mode='linear')

    def _create_batch_norm(self):
        return nn.BatchNorm1d(self.in_channels)

    def _create_local_residual(self):
        return nn.Conv1d(self.in_channels, self.out_channels, kernel_size=1, bias=False)

    def _create_nonlinear_opts(self):
        return nn.Sequential(
            nn.Conv1d(self.in_channels, self.hidden_width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(self.hidden_width, self.out_channels, kernel_size=1, bias=False)
        )
    
    def _create_spectral_opts(self):
        return SpeConv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            opt_size=self.spe_opt_size
        ) if self.spe_opt_size is not None else None
    
    def _create_spatial_opts(self):
        return SpaConv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.spa_opt_size
        ) if self.spa_opt_size is not None else None

    def _create_history_skip(self):
        history_skip = []
        for history_channel in self.history_channels:
            if history_channel > 0:
                history_skip.append(nn.Conv1d(history_channel, self.out_channels, kernel_size=1, bias=False))
        return nn.ModuleList(history_skip)


class OperatorLayer2d(BaseOperatorLayer):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, att_residual=False):
        super().__init__(size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size, spa_opt_size, num_heads, d_head, att_residual)

    def _interpolate(self, input):
        return input if input.shape[-2:] == self.size else F.interpolate(input, size=self.size, mode='bilinear')

    def _create_batch_norm(self):
        return nn.BatchNorm2d(self.in_channels)
    
    def _create_local_residual(self):
            return nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, bias=False)
    
    def _create_nonlinear_opts(self):
        return nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.hidden_width, self.out_channels, kernel_size=1, bias=False)
        )
    
    def _create_spectral_opts(self):
        return SpeConv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            opt_size=self.spe_opt_size
        ) if self.spe_opt_size is not None else None
    
    def _create_spatial_opts(self):
        return SpaConv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.spa_opt_size
        ) if self.spa_opt_size is not None else None

    def _create_history_skip(self):
        history_skip = []
        for history_channel in self.history_channels:
            if history_channel > 0:
                history_skip.append(nn.Conv2d(history_channel, self.out_channels, kernel_size=1, bias=False))
        return nn.ModuleList(history_skip)

class OperatorLayer3d(BaseOperatorLayer):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, att_residual=False):
        super().__init__(size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size, spa_opt_size, num_heads, d_head, att_residual)

    def _interpolate(self, input):
        return input if input.shape[-3:] == self.size else F.interpolate(input, size=self.size, mode='trilinear')

    def _create_batch_norm(self):
        return nn.BatchNorm3d(self.in_channels)
    
    def _create_local_residual(self):
            return nn.Conv3d(self.in_channels, self.out_channels, kernel_size=1, bias=False)
    
    def _create_nonlinear_opts(self):
        return nn.Sequential(
            nn.Conv3d(self.in_channels, self.hidden_width, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(self.hidden_width, self.out_channels, kernel_size=1, bias=False)
        )

    def _create_spectral_opts(self):
        return SpeConv3d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            opt_size=self.spe_opt_size
        ) if self.spe_opt_size is not None else None
    
    def _create_spatial_opts(self):
        return SpaConv3d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.spa_opt_size
        ) if self.spa_opt_size is not None else None

    def _create_history_skip(self):
        history_skip = []
        for history_channel in self.history_channels:
            if history_channel > 0:
                history_skip.append(nn.Conv3d(history_channel, self.out_channels, kernel_size=1, bias=False))
        return nn.ModuleList(history_skip)