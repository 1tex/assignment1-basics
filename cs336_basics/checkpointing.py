from __future__ import annotations

from typing import BinaryIO, IO

import os
import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    """
    保存训练状态到磁盘（或文件对象）。

    约定保存内容：
    - model_state: model.state_dict()
    - optimizer_state: optimizer.state_dict()
    - iteration: 已完成的迭代步数（int）
    """
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "iteration": int(iteration),
    }
    torch.save(payload, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    从 checkpoint 恢复训练状态到给定的 model / optimizer，并返回保存时的 iteration。
    """
    # 测试里模型/优化器都在 CPU；这里用 map_location='cpu' 保持简单且可预期。
    payload = torch.load(src, map_location="cpu")
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    return int(payload["iteration"])


__all__ = ["save_checkpoint", "load_checkpoint"]



