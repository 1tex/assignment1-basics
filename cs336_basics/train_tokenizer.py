from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from cs336_basics.tokenizer import Tokenizer, train_bpe


def _save_vocab_json(vocab: dict[int, bytes], out_path: Path) -> None:
    """
    保存 vocab 到 json：{ "id": [byte0, byte1, ...], ... }
    用 list[int] 表示 bytes，避免编码问题。
    """
    payload = {str(i): list(bt) for i, bt in vocab.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _save_merges_txt(merges: list[tuple[bytes, bytes]], out_path: Path) -> None:
    """
    保存 merges 到 txt：每行两个 token（用 latin1 可逆地表示 0-255 bytes）。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# merges\n")
        for a, b in merges:
            f.write(f"{a.decode('latin1')} {b.decode('latin1')}\n")


def _maybe_write_subset_text(
    *,
    input_path: str,
    out_dir: Path,
    max_lines: Optional[int],
    max_bytes: Optional[int],
) -> str:
    """
    可选：把 input 的前 max_lines 行/前 max_bytes 字节写到一个临时子集文件里，用于加速 tokenizer 训练。
    若两者都为 None，则直接返回 input_path。
    """
    if max_lines is None and max_bytes is None:
        return input_path

    out_dir.mkdir(parents=True, exist_ok=True)
    subset_path = out_dir / "tokenizer_train_subset.txt"

    written_bytes = 0
    written_lines = 0
    with open(input_path, encoding="utf-8") as f_in, subset_path.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            if max_lines is not None and written_lines >= max_lines:
                break
            if max_bytes is not None and written_bytes >= max_bytes:
                break
            f_out.write(line)
            written_lines += 1
            written_bytes += len(line.encode("utf-8"))

    print(f"subset: lines={written_lines} bytes={written_bytes} -> {subset_path}")
    return str(subset_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="训练并导出 BPE tokenizer（vocab.json + merges.txt）")
    parser.add_argument("--input", type=str, required=True, help="训练语料（纯文本）路径")
    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--special_token", action="append", default=[], help="可重复指定特殊 token，如 <|endoftext|>")
    parser.add_argument("--out_vocab", type=str, required=True, help="输出 vocab.json 路径")
    parser.add_argument("--out_merges", type=str, required=True, help="输出 merges.txt 路径")
    parser.add_argument("--max_lines", type=int, default=0, help="仅用输入文件前 N 行训练（0 表示全量）")
    parser.add_argument("--max_mb", type=int, default=0, help="仅用输入文件前 N MB 训练（0 表示全量）")
    parser.add_argument("--workers", type=int, default=0, help="预分词多进程 worker 数（0/1 表示单进程）")
    parser.add_argument("--chunk_lines", type=int, default=2000, help="多进程时每个任务处理多少行")
    parser.add_argument("--verbose", action="store_true", help="打印进度（预分词/合并）")
    args = parser.parse_args(argv)

    max_lines = None if args.max_lines == 0 else int(args.max_lines)
    max_bytes = None if args.max_mb == 0 else int(args.max_mb) * 1024 * 1024
    subset_dir = Path(args.out_vocab).resolve().parent
    train_input = _maybe_write_subset_text(
        input_path=args.input,
        out_dir=subset_dir,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )

    vocab, merges = train_bpe(
        train_input,
        vocab_size=args.vocab_size,
        special_tokens=list(args.special_token),
        num_workers=args.workers,
        chunk_lines=args.chunk_lines,
        verbose=bool(args.verbose),
    )
    _save_vocab_json(vocab, Path(args.out_vocab))
    _save_merges_txt(merges, Path(args.out_merges))

    # 简单自检：确保可以 load 回来
    _ = Tokenizer.from_files(args.out_vocab, args.out_merges, special_tokens=list(args.special_token))
    print(f"saved vocab={args.out_vocab} merges={args.out_merges} (size={len(vocab)})")


if __name__ == "__main__":
    main()


