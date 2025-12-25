from __future__ import annotations

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    x: (..., seq, d_k) 其中 d_k 必须为偶数
    token_positions: (..., seq)（与 x 的 leading dims 对齐）
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0
        self.theta = float(theta)
        self.d_k = int(d_k)
        self.max_seq_len = int(max_seq_len)

        half = d_k // 2
        # inv_freq[j] = 1 / theta^(2j/d_k)
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, half, dtype=torch.float32, device=device) * (2.0 / d_k)))
        positions = torch.arange(self.max_seq_len, dtype=torch.float32, device=device)
        angles = positions[:, None] * inv_freq[None, :]  # (max_seq_len, half)

        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.d_k
        in_dtype = x.dtype
        x = x.to(torch.float32)

        # token_positions: (..., seq) -> 用于索引 cos/sin: (..., seq, half)
        pos = token_positions.to(torch.long)
        cos = self.cos[pos]  # (..., seq, half)
        sin = self.sin[pos]  # (..., seq, half)

        # x: (..., seq, d_k) -> (..., seq, half, 2)
        x_ = x.reshape(*x.shape[:-1], self.d_k // 2, 2)
        x_even = x_[..., 0]  # (..., seq, half)
        x_odd = x_[..., 1]   # (..., seq, half)

        # 2D 旋转
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        out = torch.stack([out_even, out_odd], dim=-1).reshape_as(x)
        return out.to(in_dtype)


__all__ = ["RotaryPositionalEmbedding"]


