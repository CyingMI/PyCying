import torch
import torch.nn as nn
from .spa_attention import SpaAttention
from .spa_conv import SpaConv2d

class BaseOperatorLayer(nn.Module):
    def __init__(
            self,
            size,
            in_channels,
            out_channels,
            hidden_width,
            spa_opt_size=None,
            num_heads=None,
            d_head=None,
            num_steps=1
        ):
        super().__init__()
        self.size = size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_width = hidden_width
        self.spa_opt_size = spa_opt_size
        self.num_heads = num_heads
        self.d_head = d_head
        self.num_steps = num_steps

        self.spa_attention = SpaAttention(
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            num_heads=self.num_heads,
            d_head=self.d_head
        ) if self.num_heads is not None and self.d_head is not None else None
        self.layer_query = nn.Parameter(torch.zeros(out_channels), requires_grad=True)
        self.nonlinear_opts = self._create_nonlinear_opts()
        self.spatial_opts = self._create_spatial_opts()

    def forward(self, history):
        input = history[-1]
        history_opts = self._nonlocal_residual(history)

        for _ in range(self.num_steps):
            hidden_states = [history_opts, self.nonlinear_opts(input)]
            if self.spatial_opts is not None:
                hidden_states.append(self.spatial_opts(input))
            if self.num_heads is not None and self.d_head is not None:
                hidden_states.append(self.spa_attention(input))

            hidden_states = torch.stack(hidden_states, dim=0)
            spatial_opts = self._merge_opts(hidden_states)
            input = input + spatial_opts / self.num_steps

        return input

    def _interpolate(self, input):
        raise NotImplementedError

    def _create_nonlinear_opts(self):
        raise NotImplementedError

    def _create_spatial_opts(self):
        raise NotImplementedError

    def _merge_opts(self, hidden_states):
        raise NotImplementedError

    def _nonlocal_residual(self, history):
        raise NotImplementedError


class OperatorLayer2d(BaseOperatorLayer):
    def __init__(
            self,
            size,
            in_channels,
            out_channels,
            hidden_width,
            spa_opt_size=None,
            num_heads=None,
            d_head=None,
            num_steps=1
        ):
        super().__init__(
            size,
            in_channels,
            out_channels,
            hidden_width,
            spa_opt_size,
            num_heads,
            d_head,
            num_steps
        )

    def _create_nonlinear_opts(self):
        return nn.Sequential(
            nn.Conv2d(self.out_channels, self.hidden_width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.hidden_width, self.out_channels, kernel_size=1, bias=False)
        )
    
    def _create_spatial_opts(self):
        return SpaConv2d(
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=self.spa_opt_size
        ) if self.spa_opt_size is not None else None

    def _merge_opts(self, hidden_states):
        channel_states = hidden_states.mean(dim=[-2,-1])
        weights = torch.einsum(
            'n B C, C -> n B',
            channel_states,
            self.layer_query
        )
        output = torch.einsum(
            'n B C W H, n B -> B C W H',
            hidden_states,
            weights.softmax(dim=0)
        )
        return output

    def _nonlocal_residual(self, history):
        history_scores = torch.einsum(
            'N B d, d -> N B',
            history.mean(dim=[-2,-1]),
            self.layer_query
        )
        history_opts = torch.einsum(
            'N B C W H, N B -> B C W H',
            history,
            history_scores.softmax(dim=0)
        )
        return history_opts