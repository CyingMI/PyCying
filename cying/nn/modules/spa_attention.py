import torch
import torch.nn as nn

class SpaAttention(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads, d_head):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.d_head = d_head
        self.q_linear = nn.Conv1d(self.in_channels, self.num_heads * self.d_head, kernel_size=1, bias=False)
        self.k_linear = nn.Conv1d(self.in_channels, self.num_heads * self.d_head, kernel_size=1, bias=False)
        self.v_linear = nn.Conv1d(self.in_channels, self.num_heads * self.d_head, kernel_size=1, bias=False)
        self.o_linear = nn.Conv1d(self.num_heads * self.d_head, self.out_channels, kernel_size=1, bias=False)

    def _self_attention(self, q, k, v):
        score = torch.einsum(
            'B n h Q, B n h K -> B n Q K',
            q,
            k
        ) / self.d_head**0.5
        att = torch.einsum(
            'B n Q K, B n h K -> B n h Q',
            torch.softmax(score, dim=-1),
            v
        )
        return att.flatten(1, 2)
    
    def forward(self, input):
        B, _, *D = input.shape
        input_flattened = input.view(B, self.in_channels, -1)
        q = self.q_linear(input_flattened).view(B, self.num_heads, self.d_head, -1)
        k = self.k_linear(input_flattened).view(B, self.num_heads, self.d_head, -1)
        v = self.v_linear(input_flattened).view(B, self.num_heads, self.d_head, -1)
        att = self._self_attention(q, k, v)
        return self.o_linear(att).view(B, self.out_channels, *D)