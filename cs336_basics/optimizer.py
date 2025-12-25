import math
from typing import Iterable, Optional

import torch


class AdamW(torch.optim.Optimizer):
    """
    AdamW（一个常见的参数更新规则）。

    你可以把它理解成两件事叠加在一起：
    1) 用“平滑过的梯度”（m）来更新参数，并且用另一个量（v）自动缩放步子，让更新更稳。
    2) 另外做一次“把参数往 0 拉一点”的衰减（weight_decay），这一步和梯度更新是分开的（解耦）。

    讲义里的伪代码（t 从 1 开始）：
      m = β1 m + (1-β1) g
      v = β2 v + (1-β2) g^2
      lr_t = lr * sqrt(1 - β2^t) / (1 - β1^t)
      θ = θ - lr_t * m / (sqrt(v) + eps)
      θ = θ - lr * weight_decay * θ

    形状直觉：
    - 对每个参数张量 p（形状任意），都维护同形状的 m、v，以及一个步数 step（标量）。
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if lr < 0:
            raise ValueError(f"Invalid lr: {lr}")
        if eps < 0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        beta1, beta2 = betas
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"Invalid beta1: {beta1}")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid beta2: {beta2}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    # 初次遇到这个参数：初始化状态
                    # 这里 step 从 0 开始存，但真正第一次更新会先 +1，所以公式里的 t 从 1 开始
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state["step"] += 1
                t: int = state["step"]
                m: torch.Tensor = state["m"]
                v: torch.Tensor = state["v"]

                # 更新两份“滑动平均”（都和参数同形状）
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 早期校正：因为 m、v 从 0 起步，前几步会偏小，所以用 step=t 做一次修正
                bias_correction1 = 1.0 - beta1**t
                bias_correction2 = 1.0 - beta2**t
                step_size = lr * (math.sqrt(bias_correction2) / bias_correction1)

                # 梯度驱动的更新：p -= step_size * m / (sqrt(v) + eps)
                denom = v.sqrt().add_(eps)
                p.addcdiv_(m, denom, value=-step_size)

                # 参数衰减（和上面的梯度更新分开做）：p -= lr * weight_decay * p
                if weight_decay != 0.0:
                    p.add_(p, alpha=-lr * weight_decay)

        return loss


