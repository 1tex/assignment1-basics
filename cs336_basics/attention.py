from __future__ import annotations

import math
import torch

from cs336_basics.nn_utils import softmax
from cs336_basics.rope import RotaryPositionalEmbedding


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V

    形状：
      Q: (..., q, d_k)
      K: (..., k, d_k)
      V: (..., k, d_v)
      mask(可选): (..., q, k) 或 (q, k)，其中 True 表示允许注意。
      out: (..., q, d_v)
    """
    d_k = Q.shape[-1]
    scale = 1.0 / math.sqrt(d_k)

    # scores: (..., q, k)
    scores = torch.einsum("... q d, ... k d -> ... q k", Q, K) * scale

    if mask is not None:
        mask_bool = mask.to(torch.bool)
        # 不允许的位置置为 -inf，使 softmax 后概率为 0
        scores = scores.masked_fill(~mask_bool, float("-inf"))

        # 关键边界：如果某一行（某个 query）全是 False，则这一行全 -inf 会导致 softmax NaN
        all_masked = ~mask_bool.any(dim=-1, keepdim=True)  # (..., q, 1)
        scores = scores.masked_fill(all_masked, 0.0)

    probs = softmax(scores, dim=-1)  # (..., q, k)

    if mask is not None:
        probs = probs * mask_bool.to(probs.dtype)  # all-masked 行 -> 全 0

    out = torch.einsum("... q k, ... k d -> ... q d", probs, V)
    return out


def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """
    返回形状 (seq_len, seq_len) 的 bool mask，其中 True 表示允许注意。
    因果：位置 i 只能看 j <= i。
    """
    idx = torch.arange(seq_len, device=device)
    return idx[:, None] >= idx[None, :]


def multihead_self_attention(
    x: torch.Tensor,
    q_proj_weight: torch.Tensor,
    k_proj_weight: torch.Tensor,
    v_proj_weight: torch.Tensor,
    o_proj_weight: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """
    不带 RoPE 的多头自注意力（decoder-only，带因果 mask）。

    形状：
      x: (..., seq, d_model)
      q/k/v_proj_weight: (d_model, d_model)  （按 head 拼在行维度上）
      o_proj_weight: (d_model, d_model)
      out: (..., seq, d_model)
    """
    d_model = x.shape[-1]
    assert d_model % num_heads == 0
    d_head = d_model // num_heads
    seq_len = x.shape[-2]

    # 一次性投影（每个都是 (..., seq, d_model)）
    Q = torch.einsum("... s i, o i -> ... s o", x, q_proj_weight)
    K = torch.einsum("... s i, o i -> ... s o", x, k_proj_weight)
    V = torch.einsum("... s i, o i -> ... s o", x, v_proj_weight)

    # 切分 heads：(..., seq, d_model) -> (..., heads, seq, d_head)
    def _split_heads(t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(*t.shape[:-1], num_heads, d_head)  # (..., seq, heads, d_head)
        return t.transpose(-3, -2)  # (..., heads, seq, d_head)

    Qh, Kh, Vh = map(_split_heads, (Q, K, V))

    # 因果 mask（广播到 batch/head）
    m = causal_mask(seq_len, device=x.device)

    Oh = scaled_dot_product_attention(Qh, Kh, Vh, mask=m)  # (..., heads, seq, d_head)

    # 拼回：(..., heads, seq, d_head) -> (..., seq, d_model)
    O = Oh.transpose(-3, -2).reshape(*x.shape[:-1], d_model)

    # 输出投影
    out = torch.einsum("... s i, o i -> ... s o", O, o_proj_weight)
    return out


def multihead_self_attention_with_rope(
    x: torch.Tensor,
    q_proj_weight: torch.Tensor,
    k_proj_weight: torch.Tensor,
    v_proj_weight: torch.Tensor,
    o_proj_weight: torch.Tensor,
    num_heads: int,
    theta: float,
    max_seq_len: int,
    token_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    带 RoPE 的多头自注意力：对每个 head 的 Q/K（d_head 维）应用 RoPE，然后做因果 SDPA。
    """
    d_model = x.shape[-1]
    assert d_model % num_heads == 0
    d_head = d_model // num_heads
    seq_len = x.shape[-2]
    lead = x.shape[:-2]

    # positions: (*lead, seq)
    if token_positions is None:
        positions = torch.arange(seq_len, device=x.device).expand(*lead, seq_len)
    else:
        positions = token_positions.to(torch.long)

    # 投影
    Q = torch.einsum("... s i, o i -> ... s o", x, q_proj_weight)
    K = torch.einsum("... s i, o i -> ... s o", x, k_proj_weight)
    V = torch.einsum("... s i, o i -> ... s o", x, v_proj_weight)

    def _split_heads(t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(*t.shape[:-1], num_heads, d_head)  # (..., seq, heads, d_head)
        return t.transpose(-3, -2)  # (..., heads, seq, d_head)

    Qh, Kh, Vh = map(_split_heads, (Q, K, V))

    # RoPE：token_positions 从 (*lead, seq) -> (*lead, heads, seq)
    pos_h = positions.unsqueeze(-2).expand(*lead, num_heads, seq_len)
    rope = RotaryPositionalEmbedding(theta=theta, d_k=d_head, max_seq_len=max_seq_len, device=x.device)
    Qh = rope(Qh, pos_h)
    Kh = rope(Kh, pos_h)

    m = causal_mask(seq_len, device=x.device)
    Oh = scaled_dot_product_attention(Qh, Kh, Vh, mask=m)

    O = Oh.transpose(-3, -2).reshape(*lead, seq_len, d_model)
    out = torch.einsum("... s i, o i -> ... s o", O, o_proj_weight)
    return out


__all__ = [
    "scaled_dot_product_attention",
    "causal_mask",
    "multihead_self_attention",
    "multihead_self_attention_with_rope",
]


