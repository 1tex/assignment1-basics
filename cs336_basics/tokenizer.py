"""
BPE tokenizer training与编码/解码实现。
"""

from __future__ import annotations

from collections import Counter
import itertools
import multiprocessing as mp
from typing import Iterable, Iterator, Tuple

import regex as re

# GPT-2 预分词正则（来自讲义）
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_PAT_REGEX = re.compile(PAT)


def _compile_special_regex(special_tokens: list[str] | None) -> re.Pattern | None:
    if not special_tokens:
        return None
    # 为避免重叠，按长度降序并捕获
    sorted_specials = sorted(special_tokens, key=len, reverse=True)
    pattern = "(" + "|".join(re.escape(tok) for tok in sorted_specials) + ")"
    return re.compile(pattern)


def _pretokenize(text: str, special_tokens: list[str] | None) -> Counter[Tuple[bytes, ...]]:
    """
    将文本分块（特殊 token 处切分），再用 GPT-2 regex 预分词。
    结果是每个预 token 的 bytes 序列（元组）到频次的计数。
    """
    counter: Counter[Tuple[bytes, ...]] = Counter()
    special_re = _compile_special_regex(special_tokens)
    segments: Iterable[Tuple[str, bool]]
    if special_re:
        parts = special_re.split(text)
        segments = ((part, part in (special_tokens or [])) for part in parts if part)
    else:
        segments = ((text, False),)

    for segment, is_special in segments:
        if is_special:
            # 训练时不在正文中统计特殊 token
            continue
        for match in _PAT_REGEX.finditer(segment):
            pretoken = match.group(0)
            if not pretoken:
                continue
            bt = pretoken.encode("utf-8")
            counter[tuple(bytes([b]) for b in bt)] += 1
    return counter


def _byte_to_singletons(bt: bytes) -> list[bytes]:
    return [bytes([b]) for b in bt]


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_workers: int = 0,
    chunk_lines: int = 2000,
    verbose: bool = False,
    **_ignored,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    训练字节级 BPE，返回 vocab 与 merges。
    """
    num_workers = int(num_workers)
    chunk_lines = int(chunk_lines)
    if chunk_lines <= 0:
        raise ValueError("chunk_lines must be > 0")

    if verbose:
        print(f"[train_bpe] input={input_path} vocab_size={vocab_size} workers={num_workers} chunk_lines={chunk_lines}")

    # 预分词计数：默认单进程（保持测试性能）；大语料可用多进程按“行块”并行。
    if num_workers <= 1:
            with open(input_path, encoding="utf-8") as f:
                text = f.read()
            pretoken_counter = _pretokenize(text, special_tokens)
    else:
        def _worker(lines: list[str]) -> Counter[Tuple[bytes, ...]]:
            # 重要：按“行”切块，保留行内原样（包含换行符），避免 chunk 边界改变正则分词结果
            return _pretokenize("".join(lines), special_tokens)

        pretoken_counter: Counter[Tuple[bytes, ...]] = Counter()
        with open(input_path, encoding="utf-8") as f:
            # 把文件按 chunk_lines 行切成块
            chunks = iter(lambda: list(itertools.islice(f, chunk_lines)), [])
            with mp.Pool(processes=num_workers) as pool:
                n_chunks = 0
                n_lines = 0
                for c in pool.imap_unordered(_worker, chunks, chunksize=1):
                    pretoken_counter.update(c)
                    n_chunks += 1
                    # c 的 key 数很大，行数无法从 Counter 推回；这里只做近似进度显示
                    n_lines += chunk_lines
                    if verbose and (n_chunks % 20 == 0):
                        print(f"[train_bpe] pretoken chunks={n_chunks} (~lines={n_lines}) unique_pretokens={len(pretoken_counter)}")

    vocab: dict[int, bytes] = {}
    merges: list[tuple[bytes, bytes]] = []

    # 先放特殊 token
    next_id = 0
    seen_tokens = set()
    for tok in special_tokens:
        bt = tok.encode("utf-8")
        if bt in seen_tokens:
            continue
        vocab[next_id] = bt
        seen_tokens.add(bt)
        next_id += 1

    # 初始化 256 个字节 token
    for b in range(256):
        bt = bytes([b])
        if bt in seen_tokens:
            continue
        vocab[next_id] = bt
        seen_tokens.add(bt)
        next_id += 1

    # 若目标词表已达到或超出，不再合并
    if vocab_size <= len(vocab):
        return vocab, merges

    # 将预 token 转成可就地更新的结构
    token_seqs = [{"tokens": list(seq), "count": count} for seq, count in pretoken_counter.items()]

    # 初始 pair 频次
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    for item in token_seqs:
        toks = item["tokens"]
        cnt = item["count"]
        for i in range(len(toks) - 1):
            pair_counts[(toks[i], toks[i + 1])] += cnt

    def _inc(pair_counts: Counter, pair: tuple[bytes, bytes], delta: int):
        if delta == 0:
            return
        pair_counts[pair] += delta
        if pair_counts[pair] <= 0:
            pair_counts.pop(pair, None)

    target_merges = vocab_size - len(vocab)
    while len(vocab) < vocab_size and pair_counts:
        best_pair, best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if best_count <= 0:
            break
        new_token = best_pair[0] + best_pair[1]

        merges.append(best_pair)
        vocab[len(vocab)] = new_token
        if verbose and (len(merges) % 100 == 0 or len(merges) == 1):
            print(f"[train_bpe] merges={len(merges)}/{target_merges} vocab={len(vocab)}/{vocab_size}")

        # 在所有序列中应用该合并，并增量更新 pair_counts
        for item in token_seqs:
            toks = item["tokens"]
            cnt = item["count"]
            if len(toks) < 2:
                continue
            merged: list[bytes] = []
            i = 0
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == best_pair[0] and toks[i + 1] == best_pair[1]:
                    prev_tok = merged[-1] if merged else None
                    next_tok = toks[i + 2] if i + 2 < len(toks) else None

                    # 移除受影响的旧 pair
                    if prev_tok is not None:
                        _inc(pair_counts, (prev_tok, toks[i]), -cnt)
                    _inc(pair_counts, (toks[i], toks[i + 1]), -cnt)
                    if next_tok is not None:
                        _inc(pair_counts, (toks[i + 1], next_tok), -cnt)

                    merged_token = new_token
                    merged.append(merged_token)

                    # 增加新的 pair
                    if prev_tok is not None:
                        _inc(pair_counts, (prev_tok, merged_token), cnt)
                    if next_tok is not None:
                        _inc(pair_counts, (merged_token, next_tok), cnt)

                    i += 2
                else:
                    merged.append(toks[i])
                    i += 1
            item["tokens"] = merged

        # best_pair 不再存在
        pair_counts.pop(best_pair, None)

    return vocab, merges


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab: dict[int, bytes] = dict(vocab)
        self.special_tokens = special_tokens or []
        self.special_bytes = [tok.encode("utf-8") for tok in self.special_tokens]
        # 若特殊 token 不在词表，则追加
        existing_values = set(self.vocab.values())
        for bt in self.special_bytes:
            if bt not in existing_values:
                self.vocab[len(self.vocab)] = bt
                existing_values.add(bt)

        self.token_to_id = {v: k for k, v in self.vocab.items()}
        self.merges = merges
        self.special_regex = _compile_special_regex(self.special_tokens)
        self._build_ranks()

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        import json

        with open(vocab_filepath, encoding="utf-8") as f:
            vocab_json = json.load(f)
        vocab = {int(k): bytes(v) if isinstance(v, list) else v.encode("latin1") for k, v in vocab_json.items()}

        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip().split(" ")
                if len(parts) == 2:
                    merges.append((parts[0].encode("latin1"), parts[1].encode("latin1")))
        return cls(vocab, merges, special_tokens)

    def _split_with_special(self, text: str) -> Iterator[tuple[str, bool]]:
        if not self.special_regex:
            yield text, False
            return
        for part in self.special_regex.split(text):
            if part == "":
                continue
            yield part, part in self.special_tokens

    def _build_ranks(self):
        self.bpe_ranks = {pair: i for i, pair in enumerate(self.merges)}

    def _get_pair_ranks(self, word: list[bytes]) -> set[tuple[bytes, bytes]]:
        return set(zip(word, word[1:]))

    def _apply_bpe(self, token_bytes: bytes) -> list[int]:
        """
        高效 BPE：每次合并当前最小 rank 的 pair，直到无可合并对。
        """
        word = _byte_to_singletons(token_bytes)
        if len(word) == 1:
            return [self.token_to_id[word[0]]]

        pairs = self._get_pair_ranks(word)
        while True:
            min_rank = None
            min_pair = None
            for pair in pairs:
                rank = self.bpe_ranks.get(pair)
                if rank is None:
                    continue
                if (min_rank is None) or (rank < min_rank):
                    min_rank = rank
                    min_pair = pair
            if min_pair is None:
                break

            new_word: list[bytes] = []
            i = 0
            first, second = min_pair
            merged_token = first + second
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(merged_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
            pairs = self._get_pair_ranks(word)

        return [self.token_to_id[t] for t in word]

    def encode(self, text: str) -> list[int]:
        return list(self.encode_iterable([text]))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            for segment, is_special in self._split_with_special(text):
                if is_special:
                    yield self.token_to_id[segment.encode("utf-8")]
                else:
                    for match in _PAT_REGEX.finditer(segment):
                        bt = match.group(0).encode("utf-8")
                        yield from self._apply_bpe(bt)

    def decode(self, ids: list[int]) -> str:
        # 将 id 映射回 bytes，拼接后解码，非法序列用 U+FFFD 替换
        pieces: list[bytes] = []
        for idx in ids:
            if idx in self.vocab:
                pieces.append(self.vocab[idx])
        return b"".join(pieces).decode("utf-8", errors="replace")


__all__ = ["train_bpe", "Tokenizer"]

