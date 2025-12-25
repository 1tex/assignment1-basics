from __future__ import annotations

import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    数值稳定 softmax：softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
    支持任意形状，沿指定 dim 归一化。
    """
    # 对指定维度取最大值并保留维度，便于广播
    x_max = torch.max(x, dim=dim, keepdim=True).values
    x_shifted = x - x_max
    exp_x = torch.exp(x_shifted)
    denom = torch.sum(exp_x, dim=dim, keepdim=True)
    return exp_x / denom


def silu(x: torch.Tensor) -> torch.Tensor:
    """
    SiLU / Swish: x * sigmoid(x)
    """
    return x * torch.sigmoid(x)


__all__ = ["softmax", "silu"]


