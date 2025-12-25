from __future__ import annotations

import math


def get_lr_cosine_schedule(
    *,
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """
    余弦学习率调度（带线性 warmup），按讲义定义的分段函数：

    - 若 it < warmup_iters：
        lr = (it / warmup_iters) * max_learning_rate
    - 若 warmup_iters <= it <= cosine_cycle_iters：
        lr = min_learning_rate + 0.5*(1+cos((it-warmup_iters)/(cosine_cycle_iters-warmup_iters)*pi))*(max-min)
    - 若 it > cosine_cycle_iters：
        lr = min_learning_rate
    """
    it = int(it)
    warmup_iters = int(warmup_iters)
    cosine_cycle_iters = int(cosine_cycle_iters)
    max_learning_rate = float(max_learning_rate)
    min_learning_rate = float(min_learning_rate)

    if warmup_iters < 0:
        raise ValueError("warmup_iters must be >= 0")
    if cosine_cycle_iters < 0:
        raise ValueError("cosine_cycle_iters must be >= 0")
    if cosine_cycle_iters < warmup_iters:
        raise ValueError("cosine_cycle_iters must be >= warmup_iters")

    # 1) 线性 warmup：it=0 -> 0；it=warmup_iters -> max_learning_rate（注意这里用 <）
    if warmup_iters > 0 and it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate

    # 2) 余弦退火区间（含边界）：warmup_iters <= it <= cosine_cycle_iters
    if it <= cosine_cycle_iters:
        # 如果 warmup_iters == cosine_cycle_iters，这一段没有“退火长度”，直接返回 max（边界会与 min 不一致）
        # 讲义/测试里不会用到这个退化情况；这里选择返回 max_learning_rate。
        if cosine_cycle_iters == warmup_iters:
            return max_learning_rate

        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)  # 0 -> 1
        cosine = math.cos(progress * math.pi)  # 1 -> -1
        return min_learning_rate + 0.5 * (1.0 + cosine) * (max_learning_rate - min_learning_rate)

    # 3) 退火结束后保持最小学习率
    return min_learning_rate


__all__ = ["get_lr_cosine_schedule"]


