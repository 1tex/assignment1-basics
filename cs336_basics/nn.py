from __future__ import annotations

import torch
from torch import nn


class Linear(nn.Module):
    """
    无 bias 的线性层：y = x @ W^T
    - W 形状: (out_features, in_features)
    - x 形状: (..., in_features)
    - y 形状: (..., out_features)
    """

    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)

        self.W = nn.Parameter(torch.empty((self.out_features, self.in_features), device=device, dtype=dtype))

        # 初始化：截断正态 N(0, 2/(din+dout))，截断到 [-3σ, 3σ]
        std = (2.0 / (self.in_features + self.out_features)) ** 0.5
        nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 不用 nn.Linear / F.linear；用 einsum 表达批量矩阵乘
        return torch.einsum("... i, o i -> ... o", x, self.W)


class Embedding(nn.Module):
    """
    embedding 查表：
    - weight 形状: (num_embeddings, embedding_dim)
    - token_ids 形状: (...,) 且 dtype=long/int
    - 输出形状: (..., embedding_dim)
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)

        self.weight = nn.Parameter(torch.empty((self.num_embeddings, self.embedding_dim), device=device, dtype=dtype))

        # 初始化：截断正态 N(0,1)，截断到 [-3, 3]
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """
    RMSNorm（按最后一维）：
      y = x / rms(x) * g
      rms(x) = sqrt(mean(x^2) + eps)

    重要：按作业要求，计算 rms 前先把 x upcast 到 float32，再在末尾转回原 dtype。
    """

    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((self.d_model,), device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x32 = x.to(torch.float32)
        # (..., d_model) -> (..., 1)
        rms = torch.sqrt(torch.mean(x32 * x32, dim=-1, keepdim=True) + self.eps)
        y = (x32 / rms) * self.weight.to(torch.float32)
        return y.to(in_dtype)


class SwiGLU(nn.Module):
    """
    SwiGLU FFN：
      out = W2( SiLU(W1 x) ⊙ (W3 x) )
    其中 ⊙ 是逐元素乘法（gating）。
    """

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)

        # 只存参数，不用 nn.Linear / F.linear
        self.w1 = nn.Parameter(torch.empty((self.d_ff, self.d_model), device=device, dtype=dtype))
        self.w2 = nn.Parameter(torch.empty((self.d_model, self.d_ff), device=device, dtype=dtype))
        self.w3 = nn.Parameter(torch.empty((self.d_ff, self.d_model), device=device, dtype=dtype))

        # 初始化：简单使用 Linear 的 std 规则（足够通过测试；测试会覆盖权重）
        std_inout = (2.0 / (self.d_model + self.d_ff)) ** 0.5
        nn.init.trunc_normal_(self.w1, mean=0.0, std=std_inout, a=-3 * std_inout, b=3 * std_inout)
        nn.init.trunc_normal_(self.w3, mean=0.0, std=std_inout, a=-3 * std_inout, b=3 * std_inout)
        std_mid = (2.0 / (self.d_ff + self.d_model)) ** 0.5
        nn.init.trunc_normal_(self.w2, mean=0.0, std=std_mid, a=-3 * std_mid, b=3 * std_mid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        x_w1 = torch.einsum("... i, o i -> ... o", x, self.w1)  # (..., d_ff)
        x_w3 = torch.einsum("... i, o i -> ... o", x, self.w3)  # (..., d_ff)
        gated = (x_w1 * torch.sigmoid(x_w1)) * x_w3  # SiLU(x_w1) ⊙ x_w3
        out = torch.einsum("... i, o i -> ... o", gated, self.w2)  # (..., d_model)
        return out


