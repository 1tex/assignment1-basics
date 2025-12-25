from __future__ import annotations

import math
from typing import Optional

import torch


def _apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    logits: (..., vocab)
    temperature:
      - >0:  logits / temperature
      - ==0: 退化为 argmax（在采样函数里处理）
    """
    temperature = float(temperature)
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0.0:
        return logits
    return logits / temperature


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    probs: (vocab,) 概率和为 1
    返回：只保留累计概率 >= top_p 的最小集合，其余置 0，并重新归一化。
    """
    top_p = float(top_p)
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")

    # 从大到小排序
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cdf = torch.cumsum(sorted_probs, dim=-1)

    # 找到最小 k，使得 cdf[k] >= top_p
    # 先得到 mask：cdf <= top_p 的部分都保留；再保证至少保留一个 token（最大那个）
    keep = cdf <= top_p
    keep[..., 0] = True

    filtered_sorted = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
    # 映射回原 vocab 顺序
    filtered = torch.zeros_like(probs)
    filtered.scatter_(dim=-1, index=sorted_idx, src=filtered_sorted)

    s = filtered.sum()
    if s.item() == 0.0:
        # 理论上不会发生（至少保留了一个），但防御一下
        return probs
    return filtered / s


def sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> int:
    """
    从一维 logits (vocab,) 里采样一个 token id。
    支持：
    - 温度缩放（temperature）
    - top-p（nucleus）采样
    """
    if logits.ndim != 1:
        raise ValueError("logits must be 1D (vocab,)")

    temperature = float(temperature)
    if temperature == 0.0:
        return int(torch.argmax(logits).item())

    logits_t = _apply_temperature(logits, temperature)
    probs = torch.softmax(logits_t, dim=-1)
    if top_p < 1.0:
        probs = _top_p_filter(probs, top_p)

    idx = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(idx.item())


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    自回归生成：给定 prompt_ids，循环生成最多 max_new_tokens 个新 token。

    约定：
    - prompt_ids: (seq,) 或 (batch, seq) 的 long tensor
    - 返回：同维度，seq 维度变长（追加生成的 token）
    """
    if prompt_ids.dtype != torch.long:
        raise ValueError("prompt_ids must be torch.long")
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids.unsqueeze(0)  # (1, S)
        squeeze_out = True
    elif prompt_ids.ndim == 2:
        squeeze_out = False
    else:
        raise ValueError("prompt_ids must be 1D or 2D")

    B, S = prompt_ids.shape
    out = prompt_ids

    for _ in range(int(max_new_tokens)):
        logits = model(out)  # (B, seq, V)
        next_logits = logits[:, -1, :]  # (B, V)

        next_ids = []
        for b in range(B):
            next_id = sample_from_logits(
                next_logits[b],
                temperature=temperature,
                top_p=top_p,
                generator=generator,
            )
            next_ids.append(next_id)
        next_ids_t = torch.tensor(next_ids, device=out.device, dtype=torch.long).unsqueeze(1)  # (B,1)

        out = torch.cat([out, next_ids_t], dim=1)

        if eos_token_id is not None:
            # 所有 batch 都遇到 eos 就提前停
            if torch.all(out[:, -1] == int(eos_token_id)):
                break

    return out.squeeze(0) if squeeze_out else out


__all__ = ["sample_from_logits", "generate"]






