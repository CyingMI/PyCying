import torch
import torch.nn as nn
import torch.nn.functional as F
from .spa_attention import SpaAttention
from .spa_conv import SpaConv1d, SpaConv2d, SpaConv3d
from .spe_conv import SpeConv1d, SpeConv2d, SpeConv3d

class BaseOperatorLayer(nn.Module):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, residual=True, att_residual=False):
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
        self.residual = residual
        self.att_residual = att_residual

        self.spa_attention = SpaAttention(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            num_heads=self.num_heads,
            d_head=self.d_head
        ) if self.num_heads is not None and self.d_head is not None else None
        self.query_opt_merge = nn.Parameter(torch.zeros(out_channels), requires_grad=True)
        self.query_residual = nn.Parameter(torch.zeros(out_channels), requires_grad=True) if self.att_residual else None
        self.history_skip = self._create_history_skip() if self.att_residual else None
        self.nonlinear_opts = self._create_nonlinear_opts()
        self.spectral_opts = self._create_spectral_opts()
        self.spatial_opts = self._create_spatial_opts()

    def forward(self, history):
        hidden_states = [self.nonlinear_opts(history[-1])]
        if self.spectral_opts is not None:
            hidden_states.append(self.spectral_opts(history[-1]))
        if self.spatial_opts is not None:
            hidden_states.append(self.spatial_opts(history[-1]))
        if self.num_heads is not None and self.d_head is not None:
            hidden_states.append(self.spa_attention(history[-1]))
        hidden_states = torch.stack(hidden_states, dim=0)
        outputs = self._merge_opts(hidden_states)
        history_opts = self._nonlocal_residual(history) if self.att_residual else 0
        outputs = self._interpolate(outputs) + history_opts
        outputs = outputs + self._interpolate(history[-1]) if self.residual else outputs
        return outputs

    def _interpolate(self, input):
        raise NotImplementedError

    def _create_batch_norm(self):
        raise NotImplementedError
    
    def _create_nonlinear_opts(self):
        raise NotImplementedError
    
    def _create_spectral_opts(self):
        raise NotImplementedError

    def _create_spatial_opts(self):
        raise NotImplementedError

    def _create_history_skip(self):
        raise NotImplementedError

    def _merge_opts(self, hidden_states):
        raise NotImplementedError

    def _nonlocal_residual(self, history):
        raise NotImplementedError


class OperatorLayer1d(BaseOperatorLayer):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, residual=True, att_residual=False):
        super().__init__(size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size, spa_opt_size, num_heads, d_head, residual, att_residual)

    def _interpolate(self, input):
        return input if input.shape[-1:] == self.size else F.interpolate(input, size=self.size, mode='linear')

    def _create_batch_norm(self):
        return nn.BatchNorm1d(self.in_channels)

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

    def _merge_opts(self, hidden_states):
        channel_states = hidden_states.mean(dim=[-1])
        weights = torch.einsum(
            'n B C, C -> n B',
            channel_states,
            self.query_opt_merge
        )
        output = torch.einsum(
            'n B C d, n B -> B C d',
            hidden_states,
            weights.softmax(dim=0)
        )
        return output

    def _nonlocal_residual(self, history):
        history_skips = []
        history_scores = []
        for skip, hist in zip(self.history_channels, history):
            if skip > 0:
                history_skips.append(self.history_skip[len(history_skips)](self._interpolate(hist)))
                history_scores.append(torch.einsum('B d, d -> B', history_skips[-1].mean(dim=[-1]), self.query_residual))
        history_opts = torch.einsum(
            'B C W H N, B N -> B C W H',
            torch.stack(history_skips, dim=-1),
            torch.stack(history_scores, dim=-1).softmax(dim=-1)
        ) if len(history_skips) > 0 else 0
        return history_opts


class OperatorLayer2d(BaseOperatorLayer):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, residual=True, att_residual=False):
        super().__init__(size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size, spa_opt_size, num_heads, d_head, residual, att_residual)

    def _interpolate(self, input):
        return input if input.shape[-2:] == self.size else F.interpolate(input, size=self.size, mode='bilinear')

    def _create_batch_norm(self):
        return nn.BatchNorm2d(self.in_channels)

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

    def _merge_opts(self, hidden_states):
        channel_states = hidden_states.mean(dim=[-2,-1])
        weights = torch.einsum(
            'n B C, C -> n B',
            channel_states,
            self.query_opt_merge
        )
        output = torch.einsum(
            'n B C W H, n B -> B C W H',
            hidden_states,
            weights.softmax(dim=0)
        )
        return output
    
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
        return history_opts

class OperatorLayer3d(BaseOperatorLayer):
    def __init__(self, size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size=None, spa_opt_size=None, num_heads=None, d_head=None, residual=True, att_residual=False):
        super().__init__(size, in_channels, out_channels, history_channels, hidden_width, spe_opt_size, spa_opt_size, num_heads, d_head, residual, att_residual)

    def _interpolate(self, input):
        return input if input.shape[-3:] == self.size else F.interpolate(input, size=self.size, mode='trilinear')

    def _create_batch_norm(self):
        return nn.BatchNorm3d(self.in_channels)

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
    
    def _merge_opts(self, hidden_states):
        channel_states = hidden_states.mean(dim=[-3,-2,-1])
        weights = torch.einsum(
            'n B C, C -> n B',
            channel_states,
            self.query_opt_merge
        )
        output = torch.einsum(
            'n B C W H N, n B -> B C W H N',
            hidden_states,
            weights.softmax(dim=0)
        )
        return output
    
    def _nonlocal_residual(self, history):
        history_skips = []
        history_scores = []
        for skip, hist in zip(self.history_channels, history):
            if skip > 0:
                history_skips.append(self.history_skip[len(history_skips)](self._interpolate(hist)))
                history_scores.append(torch.einsum('B d, d -> B', history_skips[-1].mean(dim=[-3,-2,-1]), self.query_residual))
        history_opts = torch.einsum(
            'B C W H N, B N -> B C W H',
            torch.stack(history_skips, dim=-1),
            torch.stack(history_scores, dim=-1).softmax(dim=-1)
        ) if len(history_skips) > 0 else 0
        return history_opts