from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch

from cs336_basics.decoding import sample_from_logits
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import TransformerLM


@torch.no_grad()
def generate_with_context_window(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    context_length: int,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
    temperature: float = 0.8,
    top_p: float = 0.95,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    生成时用滑动窗口：每一步只把最后 context_length 个 token 喂给模型，
    这样可以生成超过 context_length 的总长度（而不触发模型里的 assert）。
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

    out = prompt_ids
    for _ in range(int(max_new_tokens)):
        x = out[:, -int(context_length) :]  # (B, <=context)
        logits = model(x)  # (B, seq, V)
        next_logits = logits[:, -1, :]  # (B, V)

        next_ids = []
        for b in range(next_logits.shape[0]):
            next_id = sample_from_logits(
                next_logits[b],
                temperature=temperature,
                top_p=top_p,
                generator=generator,
            )
            next_ids.append(next_id)
        next_ids_t = torch.tensor(next_ids, device=out.device, dtype=torch.long).unsqueeze(1)  # (B,1)
        out = torch.cat([out, next_ids_t], dim=1)

        if eos_token_id is not None and torch.all(out[:, -1] == int(eos_token_id)):
            break

    return out.squeeze(0) if squeeze_out else out


def _maybe_get_eos_id(tok: Tokenizer, eos_token: Optional[str]) -> Optional[int]:
    """
    尝试把 eos_token（字符串）映射到单个 token id。
    - 如果 tokenizer 把它当作 special token（special_regex 生效），通常会编码成单个 id。
    - 否则可能会被拆成多个 subword/byte tokens，此时返回 None（避免误停）。
    """
    if eos_token is None:
        return None
    ids = tok.encode(eos_token)
    if len(ids) == 1:
        return int(ids[0])
    return None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="从 checkpoint 生成文本（作业 1 7.4）")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--vocab_json", type=str, required=True)
    p.add_argument("--merges_txt", type=str, required=True)
    p.add_argument(
        "--special_token",
        action="append",
        default=[],
        help="可重复：传入训练时使用的 special tokens（例如 <|endoftext|>），以便生成时能正确识别 eos",
    )

    # 模型结构（必须和训练一致）
    p.add_argument("--vocab_size", type=int, required=True)
    p.add_argument("--context_length", type=int, required=True)
    p.add_argument("--num_layers", type=int, required=True)
    p.add_argument("--d_model", type=int, required=True)
    p.add_argument("--num_heads", type=int, required=True)
    p.add_argument("--d_ff", type=int, required=True)
    p.add_argument("--rope_theta", type=float, default=10_000.0)

    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--prompt", type=str, default="Once upon a time")
    p.add_argument("--num_samples", type=int, default=3)
    p.add_argument("--max_new_tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--eos_token", type=str, default="<|endoftext|>", help="遇到该 token（若能映射成单 id）则提前停止")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="runs/ts_longrun_generations.txt")

    args = p.parse_args(argv)

    device = torch.device(args.device)

    special_tokens = list(args.special_token) if args.special_token else None
    tok = Tokenizer.from_files(args.vocab_json, args.merges_txt, special_tokens=special_tokens)
    prompt_ids = torch.tensor(tok.encode(args.prompt), dtype=torch.long, device=device)
    eos_id = _maybe_get_eos_id(tok, args.eos_token)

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

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.to(device)

    g = torch.Generator(device=device)
    g.manual_seed(int(args.seed))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = (
        f"checkpoint={args.checkpoint}\n"
        f"prompt={args.prompt!r}\n"
        f"max_new_tokens={args.max_new_tokens} temperature={args.temperature} top_p={args.top_p}\n"
        f"eos_token={args.eos_token!r} eos_id={eos_id}\n"
        f"num_samples={args.num_samples} seed={args.seed}\n"
        f"model: L={args.num_layers} d={args.d_model} h={args.num_heads} d_ff={args.d_ff} ctx={args.context_length} V={args.vocab_size}\n"
        "\n"
    )

    with out_path.open("w", encoding="utf-8") as f:
        f.write(header)
        for i in range(int(args.num_samples)):
            # 为每个 sample 改一下 seed，保证多样性但可复现
            g.manual_seed(int(args.seed) + i)
            ids = generate_with_context_window(
                model,
                prompt_ids,
                context_length=args.context_length,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=eos_id,
                temperature=args.temperature,
                top_p=args.top_p,
                generator=g,
            )
            text = tok.decode(ids.tolist())
            f.write(f"=== sample {i} ===\n")
            f.write(text)
            f.write("\n\n")

    print(f"[generate] wrote: {out_path}")


if __name__ == "__main__":
    main()


