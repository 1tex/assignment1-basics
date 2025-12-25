from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol


class Logger(Protocol):
    def log(self, step: int, *, lr: float, loss: float, extra: Optional[dict[str, Any]] = None) -> None: ...


@dataclass
class ExperimentLogger:
    """
    最小实验记录器：把每步训练的关键指标写到 JSONL（每行一个 dict）。

    目标不是做“完美日志系统”，而是让你能：
    - 画 loss vs step
    - 画 loss vs wall_time
    - 记录超参（run_config）
    """

    path: Path
    run_name: str = "run"

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.time()

    def log(self, step: int, *, lr: float, loss: float, extra: Optional[dict[str, Any]] = None) -> None:
        rec: dict[str, Any] = {
            "run": self.run_name,
            "step": int(step),
            "lr": float(lr),
            "loss": float(loss),
            "wall_time_sec": float(time.time() - self._t0),
        }
        if extra:
            rec.update(extra)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@dataclass
class WandbLogger:
    """
    可选的 wandb 记录器。

    - 默认建议用 mode='offline'：不需要登录、不会上传网络，但本地会落盘并可之后 `wandb sync`。
    - 如果 wandb 不可用（未安装等），会抛出清晰错误。
    """

    project: str
    run_name: str
    mode: str = "offline"  # 'offline' | 'online' | 'disabled'
    entity: str | None = None
    tags: list[str] | None = None
    group: str | None = None
    config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        try:
            import wandb  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError("wandb is not available; install it or disable --wandb") from e

        self._wandb = wandb
        self._run = wandb.init(
            project=self.project,
            entity=self.entity,
            name=self.run_name,
            mode=self.mode,
            tags=self.tags,
            group=self.group,
            config=self.config,
        )
        self._t0 = time.time()

    def log(self, step: int, *, lr: float, loss: float, extra: Optional[dict[str, Any]] = None) -> None:
        rec: dict[str, Any] = {
            "lr": float(lr),
            "loss": float(loss),
            "wall_time_sec": float(time.time() - self._t0),
        }
        if extra:
            rec.update(extra)
        self._wandb.log(rec, step=int(step))


@dataclass
class CombinedLogger:
    """
    把多个 logger 绑在一起（比如 JSONL + wandb），每步同时记录。
    """

    loggers: list[Logger]

    def log(self, step: int, *, lr: float, loss: float, extra: Optional[dict[str, Any]] = None) -> None:
        for lg in self.loggers:
            lg.log(step, lr=lr, loss=loss, extra=extra)


__all__ = ["Logger", "ExperimentLogger", "WandbLogger", "CombinedLogger"]


