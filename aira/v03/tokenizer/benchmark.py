"""Tokenizer comparison harness: benchmark vocabulary sizes on real text.

Metrics per candidate: training time, encode/decode throughput, compression
(bytes per token), vocabulary utilization and Unicode round-trip correctness.
"""
from __future__ import annotations

import time
from collections import Counter

from .bpe import PretokenizedBPE


def stratified_sample(docs: list[tuple[str, str]], max_chars: int) -> str:
    """Deterministic, length-proportional sample across ALL documents.

    Taking text[:max_chars] of the concatenation would bias the tokenizer
    towards whichever documents come first; this gives every document (and
    therefore every domain) representation.
    """
    total = sum(len(t) for _, t in docs)
    if total == 0:
        return ""
    parts = []
    for _, text in docs:
        share = max(1, int(max_chars * len(text) / total))
        parts.append(text[:share])
    return "\n".join(parts)[:max_chars]


def benchmark_tokenizer(
    text: str,
    vocab_size: int,
    special_tokens: list[str] | tuple[str, ...] = (),
    sample_chars: int | None = None,
) -> dict:
    sample = text[:sample_chars] if sample_chars else text

    t0 = time.time()
    tok = PretokenizedBPE.train(sample, vocab_size=vocab_size, special_tokens=special_tokens)
    train_s = time.time() - t0

    t0 = time.time()
    ids = tok.encode(sample)
    encode_s = time.time() - t0

    t0 = time.time()
    decoded = tok.decode(ids)
    decode_s = time.time() - t0

    usage = Counter(ids)
    return {
        "requested_vocab": vocab_size,
        "vocab_size": tok.vocab_size,
        "reached_target": tok.vocab_size == vocab_size,
        "merges": len(tok.merges),
        "train_seconds": round(train_s, 2),
        "encode_seconds": round(encode_s, 2),
        "decode_seconds": round(decode_s, 2),
        "tokens": len(ids),
        "bytes_per_token": round(len(sample.encode("utf-8")) / max(len(ids), 1), 4),
        "tokens_per_second": round(len(ids) / max(encode_s, 1e-9), 1),
        "vocab_utilization": round(len(usage) / max(tok.vocab_size, 1), 4),
        "roundtrip_ok": decoded == sample,
    }


def benchmark_vocab_sizes(
    text: str,
    vocab_sizes: tuple[int, ...] = (16384, 32768, 49152),
    special_tokens: list[str] | tuple[str, ...] = ("<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>", "<|document|>"),
    sample_chars: int | None = None,
) -> list[dict]:
    results = []
    for vocab in vocab_sizes:
        print(f"[tokenizer] benchmarking vocab {vocab:,} ...")
        results.append(benchmark_tokenizer(text, vocab, special_tokens, sample_chars))
    return results


def summarize(results: list[dict]) -> str:
    lines = [f"{'vocab':>8} {'b/token':>8} {'tok/s':>10} {'train s':>8} {'util':>6} {'roundtrip':>9}"]
    for r in results:
        lines.append(
            f"{r['vocab_size']:>8} {r['bytes_per_token']:>8} {r['tokens_per_second']:>10,} "
            f"{r['train_seconds']:>8} {r['vocab_utilization']:>6} {str(r['roundtrip_ok']):>9}"
        )
    return "\n".join(lines)
