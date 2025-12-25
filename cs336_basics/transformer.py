from __future__ import annotations

import torch
from torch import nn

from cs336_basics.attention import multihead_self_attention_with_rope
from cs336_basics.nn import Embedding
from cs336_basics.nn import RMSNorm


class LinearNoBias(nn.Module):
    """
    无 bias 线性层，参数名为 weight（便于和测试 state_dict 对齐）。
    weight: (out_features, in_features)
    """

    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), device=device, dtype=dtype))

        # 初始化：截断正态 N(0, 2/(din+dout))，截断到 [-3σ, 3σ]
        #（测试会覆盖权重，但真实训练需要合理初始化）
        std = (2.0 / (self.in_features + self.out_features)) ** 0.5
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("... i, o i -> ... o", x, self.weight)


class SwiGLUFFN(nn.Module):
    """
    FFN(x) = W2( SiLU(W1 x) ⊙ (W3 x) )
    """

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = LinearNoBias(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = LinearNoBias(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = LinearNoBias(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.w1(x)
        b = self.w3(x)
        gated = (a * torch.sigmoid(a)) * b  # SiLU(a) ⊙ b
        return self.w2(gated)


class MultiHeadSelfAttention(nn.Module):
    """
    多头自注意力（带 RoPE + 因果 mask），参数命名与测试 state_dict 对齐：
      attn.q_proj.weight / attn.k_proj.weight / attn.v_proj.weight / attn.output_proj.weight
    """

    def __init__(self, d_model: int, num_heads: int, theta: float, max_seq_len: int, device=None, dtype=None):
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.theta = float(theta)
        self.max_seq_len = int(max_seq_len)

        self.q_proj = LinearNoBias(self.d_model, self.d_model, device=device, dtype=dtype)
        self.k_proj = LinearNoBias(self.d_model, self.d_model, device=device, dtype=dtype)
        self.v_proj = LinearNoBias(self.d_model, self.d_model, device=device, dtype=dtype)
        self.output_proj = LinearNoBias(self.d_model, self.d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        return multihead_self_attention_with_rope(
            x=x,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            o_proj_weight=self.output_proj.weight,
            num_heads=self.num_heads,
            theta=self.theta,
            max_seq_len=self.max_seq_len,
            token_positions=token_positions,
        )


class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer block（讲义图 2）：
      y = x + Attn(RMSNorm(x))
      z = y + FFN(RMSNorm(y))
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model=d_model, eps=1e-5, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(
            d_model=d_model, num_heads=num_heads, theta=theta, max_seq_len=max_seq_len, device=device, dtype=dtype
        )
        self.ln2 = RMSNorm(d_model=d_model, eps=1e-5, device=device, dtype=dtype)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        y = x + self.attn(self.ln1(x), token_positions=token_positions)
        z = y + self.ffn(self.ln2(y))
        return z


class TransformerLM(nn.Module):
    """
    Decoder-only Transformer LM：
      ids -> token_embeddings -> N blocks -> ln_final -> lm_head -> logits

    state_dict 键名对齐测试：
      token_embeddings.weight
      layers.{i}.*
      ln_final.weight
      lm_head.weight
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.context_length = int(context_length)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)

        self.token_embeddings = Embedding(self.vocab_size, self.d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=self.d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    theta=rope_theta,
                    max_seq_len=self.context_length,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model=self.d_model, eps=1e-5, device=device, dtype=dtype)
        self.lm_head = LinearNoBias(self.d_model, self.vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (..., seq)
        seq_len = token_ids.shape[-1]
        assert seq_len <= self.context_length

        x = self.token_embeddings(token_ids)  # (..., seq, d_model)
        for block in self.layers:
            x = block(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)  # (..., seq, vocab_size)
        return logits


__all__ = ["TransformerBlock", "TransformerLM"]





