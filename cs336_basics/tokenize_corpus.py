from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
from pathlib import Path

import numpy as np

from cs336_basics.tokenizer import Tokenizer


_WORKER_TOKENIZER: Tokenizer | None = None
_WORKER_ADD_EOT: str | None = None


def _worker_init(vocab_json: str, merges_txt: str, special_tokens: list[str], add_eot: str | None) -> None:
    global _WORKER_TOKENIZER, _WORKER_ADD_EOT
    _WORKER_TOKENIZER = Tokenizer.from_files(vocab_json, merges_txt, special_tokens=special_tokens)
    _WORKER_ADD_EOT = add_eot


def _tokenize_lines(lines: list[str]) -> np.ndarray:
    # 在子进程里运行：把一批行 tokenize 成 int32 1D 数组
    assert _WORKER_TOKENIZER is not None
    ids: list[int] = []
    for line in lines:
        text = line.rstrip("\n")
        if _WORKER_ADD_EOT:
            text = text + _WORKER_ADD_EOT
        ids.extend(_WORKER_TOKENIZER.encode(text))
    return np.asarray(ids, dtype=np.int32)


def tokenize_text_file_to_bin(
    *,
    input_path: str,
    vocab_json: str,
    merges_txt: str,
    output_bin: str,
    special_token: list[str],
    add_eot: str | None,
    max_lines: int | None = None,
    workers: int = 0,
    chunk_lines: int = 2000,
    log_every: int = 10000,
) -> None:
    """
    把纯文本文件逐行 tokenize 成 1D token id 序列，并写到 int32 的 raw .bin 文件。

    - output_bin 可被 train.py 用 np.memmap(dtype=int32) 直接读取
    - add_eot: 每行末尾追加的特殊 token（如 '<|endoftext|>'），None 表示不追加
    """
    workers = int(workers)
    chunk_lines = int(chunk_lines)
    log_every = int(log_every)
    if chunk_lines <= 0:
        raise ValueError("chunk_lines must be > 0")
    if log_every <= 0:
        raise ValueError("log_every must be > 0")

    tok = Tokenizer.from_files(vocab_json, merges_txt, special_tokens=special_token)
    out_p = Path(output_bin)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n_lines = 0
    n_tokens = 0
    with open(input_path, encoding="utf-8") as f_in, open(out_p, "wb") as f_out:
        if workers <= 1:
            # 单进程：简单直观
            for line in f_in:
                if max_lines is not None and n_lines >= max_lines:
                    break
                text = line.rstrip("\n")
                if add_eot:
                    text = text + add_eot
                ids = list(tok.encode_iterable([text]))
                if ids:
                    np.asarray(ids, dtype=np.int32).tofile(f_out)
                    n_tokens += len(ids)
                n_lines += 1
                if n_lines % log_every == 0:
                    print(f"lines={n_lines} tokens={n_tokens}")
        else:
            # 多进程：按行块并行 tokenize；用 imap 保持块顺序，从而输出 token 序列顺序一致
            def _chunks():
                while True:
                    if max_lines is not None and n_lines >= max_lines:
                        return
                    remain = None if max_lines is None else (max_lines - n_lines)
                    take = chunk_lines if remain is None else min(chunk_lines, remain)
                    lines = list(itertools.islice(f_in, take))
                    if not lines:
                        return
                    yield lines

            with mp.Pool(
                processes=workers,
                initializer=_worker_init,
                initargs=(vocab_json, merges_txt, list(special_token), add_eot),
            ) as pool:
                for arr in pool.imap(_tokenize_lines, _chunks(), chunksize=1):
                    arr.tofile(f_out)
                    n_tokens += int(arr.shape[0])
                    n_lines += chunk_lines  # 近似更新；不影响逻辑，仅用于进度显示
                    if n_lines % log_every == 0:
                        print(f"lines~={n_lines} tokens={n_tokens}")

    print(f"done: lines={n_lines} tokens={n_tokens} -> {output_bin}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="将原始文本 tokenize 成 1D token ids（int32 bin）")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--vocab_json", type=str, required=True)
    parser.add_argument("--merges_txt", type=str, required=True)
    parser.add_argument("--output_bin", type=str, required=True)
    parser.add_argument("--special_token", action="append", default=[], help="与训练 tokenizer 时一致的特殊 token（可重复）")
    parser.add_argument("--add_eot", type=str, default="<|endoftext|>", help="每行末尾追加的 token（空字符串表示不追加）")
    parser.add_argument("--max_lines", type=int, default=0, help="仅处理前 N 行（0 表示处理全量）")
    parser.add_argument("--workers", type=int, default=0, help="多进程 worker 数（0/1 表示单进程）")
    parser.add_argument("--chunk_lines", type=int, default=2000, help="多进程时每个任务处理多少行")
    parser.add_argument("--log_every", type=int, default=10000, help="每处理多少行打印一次进度")
    args = parser.parse_args(argv)

    max_lines = None if args.max_lines == 0 else int(args.max_lines)
    add_eot = None if args.add_eot == "" else args.add_eot

    tokenize_text_file_to_bin(
        input_path=args.input,
        vocab_json=args.vocab_json,
        merges_txt=args.merges_txt,
        output_bin=args.output_bin,
        special_token=list(args.special_token),
        add_eot=add_eot,
        max_lines=max_lines,
        workers=args.workers,
        chunk_lines=args.chunk_lines,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()


