from __future__ import annotations

import numpy as np
import torch


def get_batch(
    *,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从一条长 token 序列中随机采样语言建模的训练样本。

    输入：
    - dataset: 形状 (N,) 的 numpy 整数数组（token ids）
    - 返回：
      inputs:  (B, S) = dataset[start : start+S]
      targets: (B, S) = dataset[start+1 : start+S+1]  （永远右移 1）
    其中 start 均匀采样在 [0, N - S - 1]。
    """
    assert dataset.ndim == 1
    N = int(dataset.shape[0])
    B = int(batch_size)
    S = int(context_length)
    assert B > 0 and S > 0
    assert N >= S + 1

    # 可用的起点个数 = N - S（起点范围 [0, N-S-1]）
    num_starts = N - S
    starts = np.random.randint(0, num_starts, size=B)

    # 取出 inputs/targets
    x_np = np.stack([dataset[s : s + S] for s in starts], axis=0)
    y_np = np.stack([dataset[s + 1 : s + S + 1] for s in starts], axis=0)

    # 转成 torch.LongTensor 并放到指定 device（device 无效时让 torch 自己报错）
    x = torch.as_tensor(x_np, dtype=torch.long, device=device)
    y = torch.as_tensor(y_np, dtype=torch.long, device=device)
    return x, y


__all__ = ["get_batch"]


