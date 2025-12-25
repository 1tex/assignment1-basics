from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from cs336_basics.checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.data_loading import get_batch
from cs336_basics.experiment_log import CombinedLogger, ExperimentLogger, WandbLogger
from cs336_basics.grad_clipping import clip_grad_l2_norm
from cs336_basics.lr_schedule import get_lr_cosine_schedule
from cs336_basics.losses import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_basics.transformer import TransformerLM


def _load_token_array(path: str | os.PathLike, dtype: str = "int32") -> np.ndarray:
    """
    加载 token id 序列（1D numpy array）。
    - .npy：np.load（可 mmap）
    - 其他：按二进制 memmap（需要 dtype）
    """
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p, mmap_mode="r")
        if not isinstance(arr, np.ndarray) or arr.ndim != 1:
            raise ValueError("Expected a 1D numpy array in .npy file")
        return arr
    # 退化：按 raw 二进制文件 memmap
    return np.memmap(p, mode="r", dtype=np.dtype(dtype))


def _lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    logits: (B,S,V), targets: (B,S) -> 标量 loss（对 BS 求平均）
    """
    B, S, V = logits.shape
    # loss 计算交给 cross_entropy：内部使用 logsumexp（稳定且更省显存）
    return cross_entropy(logits.reshape(B * S, V), targets.reshape(B * S))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="最小 Transformer LM 训练脚本（作业 1 5.3）")
    parser.add_argument("--train_tokens", type=str, default="", help="训练 token 序列路径（.npy 或 raw bin）")
    parser.add_argument("--valid_tokens", type=str, default="", help="验证 token 序列路径（可选）")
    parser.add_argument("--token_dtype", type=str, default="int32", help="raw bin 的 dtype（如 int32）")

    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--context_length", type=int, required=True)
    parser.add_argument("--num_layers", type=int, required=True)
    parser.add_argument("--d_model", type=int, required=True)
    parser.add_argument("--num_heads", type=int, required=True)
    parser.add_argument("--d_ff", type=int, required=True)
    parser.add_argument("--rope_theta", type=float, default=10_000.0)

    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=0, help="每隔多少步跑一次验证（0 表示不跑）")
    parser.add_argument("--eval_batches", type=int, default=10, help="每次验证随机抽多少个 batch 做平均")
    parser.add_argument("--amp", action="store_true", help="在 CUDA 上启用 autocast（推荐 bfloat16）")
    parser.add_argument("--amp_dtype", type=str, default="bf16", help="amp dtype: bf16/fp16")
    parser.add_argument("--summary_path", type=str, default="", help="稀疏 summary 输出（tsv），只在 eval 步写一行")

    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_iters", type=int, default=10)
    parser.add_argument("--cosine_cycle_iters", type=int, default=100)

    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--save_path", type=str, default="", help="checkpoint 保存路径（可选）")
    parser.add_argument("--save_every", type=int, default=0, help="每隔多少步保存一次（0 表示不保存）")
    parser.add_argument("--resume_path", type=str, default="", help="从 checkpoint 恢复（可选）")
    parser.add_argument("--log_path", type=str, default="", help="实验日志输出路径（jsonl，可选）")
    parser.add_argument("--run_name", type=str, default="run", help="实验名称（写进日志，可选）")
    parser.add_argument("--wandb", action="store_true", help="启用 wandb 记录（默认建议配合 --wandb_mode offline）")
    parser.add_argument("--wandb_project", type=str, default="cs336-assignment1", help="wandb project 名称")
    parser.add_argument("--wandb_entity", type=str, default="", help="wandb entity（可选）")
    parser.add_argument("--wandb_mode", type=str, default="offline", help="wandb mode: offline/online/disabled")

    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device
    t0 = time.time()

    # 1) 数据
    if args.train_tokens:
        train_arr = _load_token_array(args.train_tokens, dtype=args.token_dtype)
    else:
        # 没给数据时用合成数据做 smoke-run：长度 10000 的随机 token
        train_arr = np.random.randint(0, args.vocab_size, size=10_000, dtype=np.int32)

    valid_arr = _load_token_array(args.valid_tokens, dtype=args.token_dtype) if args.valid_tokens else None

    # 2) 模型
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
        dtype=torch.float32,
    )

    # 3) 优化器
    opt = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    # 4) 可选：恢复
    it0 = 0
    if args.resume_path:
        it0 = load_checkpoint(args.resume_path, model=model, optimizer=opt)

    model.train()
    loggers = []
    if args.log_path:
        loggers.append(ExperimentLogger(Path(args.log_path), run_name=args.run_name))
    if args.wandb:
        loggers.append(
            WandbLogger(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                run_name=args.run_name,
                mode=args.wandb_mode,
                config=vars(args),
            )
        )
    logger = CombinedLogger(loggers) if loggers else None

    def _eval_valid(step: int) -> float | None:
        if valid_arr is None:
            return None
        if args.eval_every <= 0:
            return None
        if (step + 1) % args.eval_every != 0:
            return None

        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(int(args.eval_batches)):
                x_val, y_val = get_batch(
                    dataset=valid_arr,
                    batch_size=args.batch_size,
                    context_length=args.context_length,
                    device=device,
                )
                if args.amp and str(device).startswith("cuda"):
                    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        logits_val = model(x_val)
                else:
                    logits_val = model(x_val)
                loss_val = _lm_loss(logits_val, y_val)
                losses.append(float(loss_val.item()))
        model.train()
        return float(np.mean(losses)) if losses else None

    def _maybe_write_summary(step: int, *, lr: float, train_loss: float, val_loss: float | None) -> None:
        if not args.summary_path:
            return
        if val_loss is None:
            return  # 只在 eval 步写，保证文件很短

        tokens_seen = (step + 1) * int(args.batch_size) * int(args.context_length)
        wall = time.time() - t0
        tok_per_sec = tokens_seen / max(wall, 1e-9)

        mem_gb = ""
        if str(device).startswith("cuda") and torch.cuda.is_available():
            # 取当前进程的峰值显存（GB）
            mem_gb = f"{torch.cuda.max_memory_allocated()/1e9:.3f}"

        p = Path(args.summary_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text(
                "step\tlr\ttrain_loss\tval_loss\ttokens_seen\twall_time_sec\ttokens_per_sec\tmax_mem_gb\n",
                encoding="utf-8",
            )
        with p.open("a", encoding="utf-8") as f:
            f.write(
                f"{step}\t{lr:.6g}\t{train_loss:.6g}\t{val_loss:.6g}\t{tokens_seen}\t{wall:.3f}\t{tok_per_sec:.3f}\t{mem_gb}\n"
            )

    for it in range(it0, it0 + args.steps):
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        lr_t = get_lr_cosine_schedule(
            it=it,
            max_learning_rate=args.max_lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.cosine_cycle_iters,
        )
        opt.param_groups[0]["lr"] = lr_t

        x, y = get_batch(
            dataset=train_arr,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=device,
        )

        opt.zero_grad()
        if args.amp and str(device).startswith("cuda"):
            amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)  # (B,S,V)
        else:
            logits = model(x)  # (B,S,V)
        loss = _lm_loss(logits, y)
        loss.backward()

        if args.grad_clip and args.grad_clip > 0:
            clip_grad_l2_norm(model.parameters(), max_l2_norm=args.grad_clip)

        opt.step()

        loss_val = float(loss.item())
        val_loss = _eval_valid(it)
        _maybe_write_summary(it, lr=lr_t, train_loss=loss_val, val_loss=val_loss)
        if val_loss is None:
            print(f"it={it} lr={lr_t:.6g} loss={loss_val:.6g}")
        else:
            print(f"it={it} lr={lr_t:.6g} loss={loss_val:.6g} val_loss={val_loss:.6g}")
        if logger is not None:
            extra = {"val_loss": float(val_loss)} if val_loss is not None else None
            logger.log(it, lr=lr_t, loss=loss_val, extra=extra)

        if args.save_path and args.save_every and ((it + 1) % args.save_every == 0):
            save_checkpoint(model=model, optimizer=opt, iteration=it + 1, out=args.save_path)


if __name__ == "__main__":
    main()






