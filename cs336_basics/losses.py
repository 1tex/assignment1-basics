from __future__ import annotations

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    数值稳定的交叉熵（平均）：
      logits: (batch, vocab)
      targets: (batch,)
    返回标量张量（对 batch 求平均）。
    """
    # logits: (B, V)
    # 数值稳定：logsumexp(logits) = log(sum(exp(logits)))，内部会做稳定处理
    # 同时更省显存：避免显式构造 exp(shifted) 这种 (B,V) 大中间张量
    logsumexp = torch.logsumexp(logits, dim=-1)  # (B,)

    # 取正确类别的 logit（保持 dtype 与 logits 一致；下面会对齐到 logsumexp 的 dtype）
    target_logits = logits.gather(dim=-1, index=targets.view(-1, 1)).squeeze(-1)  # (B,)

    # NLL = logsumexp - target_logit
    loss_per_example = logsumexp - target_logits.to(logsumexp.dtype)
    return loss_per_example.mean()


__all__ = ["cross_entropy"]


