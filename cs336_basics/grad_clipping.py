from __future__ import annotations

from collections.abc import Iterable

import torch


def clip_grad_l2_norm(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:
    """
    将一组参数的“整体梯度”按 L2 范数裁剪到不超过 max_l2_norm（原地修改 p.grad）。

    讲义口径：若 ||g||_2 > M，则 g <- g * (M / (||g||_2 + eps))；否则不变。
    这里的 g 指把所有参数梯度拼在一起形成的大向量的整体梯度。
    """
    max_l2_norm = float(max_l2_norm)
    if max_l2_norm < 0:
        raise ValueError("max_l2_norm must be >= 0")

    # 收集所有存在的梯度（requires_grad=False 的参数会没有 grad，直接跳过）
    grads: list[torch.Tensor] = []
    for p in parameters:
        if p.grad is None:
            continue
        grads.append(p.grad)

    if len(grads) == 0:
        return

    # 计算整体 L2 norm：sqrt(sum_i ||g_i||^2)
    # 用 float32 做累加更稳；device 跟随梯度所在设备。
    device = grads[0].device
    total_sq = torch.zeros((), device=device, dtype=torch.float32)
    for g in grads:
        total_sq = total_sq + (g.detach().to(torch.float32) ** 2).sum()
    total_norm = torch.sqrt(total_sq)  # 标量张量

    # 缩放系数：clip_coef = min(1, M / (||g|| + eps))
    # 用纯张量实现避免 .item() 触发 GPU 同步。
    max_l2 = torch.tensor(max_l2_norm, device=device, dtype=torch.float32)
    clip_coef = (max_l2 / (total_norm + eps)).clamp(max=1.0)
    for g in grads:
        g.mul_(clip_coef.to(dtype=g.dtype))


__all__ = ["clip_grad_l2_norm"]


