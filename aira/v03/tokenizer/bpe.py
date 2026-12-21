"""AIRA Genesis v0.2 tokenizer: byte-level BPE with regex pre-tokenization.

The v0.1 tokenizer was plain byte-level BPE. v0.2 adds:
  * regex pre-tokenization boundaries before merges,
  * a frequency-weighted trainer (unique words x counts, not raw bytes),
  * a larger vocabulary.

Encoding applies merges per pre-token chunk, which is exact and fast because
chunks are short. decode(encode(text)) == text for any text.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


class PretokenizedBPE:
    PRETOKEN_PATTERN = re.compile(
        r"'(?:s|t|re|ve|m|ll|d)\b| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
    )

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: dict[str, int] | None = None,
    ):
        self.merges = dict(merges or {})
        self.special_tokens = dict(special_tokens or {})
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._special_inverse = {i: s for s, i in self.special_tokens.items()}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), i in self.merges.items():
            self.vocab[i] = self.vocab[a] + self.vocab[b]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | tuple[str, ...] = (),
        verbose: bool = False,
    ) -> "PretokenizedBPE":
        special_tokens = list(special_tokens)
        min_vocab = 256 + len(special_tokens)
        assert vocab_size >= min_vocab, f"vocab_size must be >= {min_vocab}"
        num_merges = vocab_size - min_vocab

        # Unique pre-token words with frequencies: cost scales with the number
        # of UNIQUE words, not with corpus length.
        word_freq = Counter(
            m.group().encode("utf-8") for m in cls.PRETOKEN_PATTERN.finditer(text)
        )
        word_ids = [list(w) for w in word_freq]
        freqs = list(word_freq.values())

        pair_counts: Counter = Counter()
        pair_where: dict[tuple[int, int], set[int]] = {}
        for wi, ids in enumerate(word_ids):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[wi]
                pair_where.setdefault(pair, set()).add(wi)

        merges: dict[tuple[int, int], int] = {}
        vocab = {i: bytes([i]) for i in range(256)}
        for m in range(num_merges):
            if not pair_counts:
                break
            pair = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            new_id = 256 + m
            merges[pair] = new_id
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
            affected = sorted(pair_where.pop(pair, ()))
            pair_counts.pop(pair, None)

            for wi in affected:
                ids, freq = word_ids[wi], freqs[wi]
                for p, c in Counter(zip(ids, ids[1:])).items():
                    pair_counts[p] -= c * freq
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    s = pair_where.get(p)
                    if s is not None:
                        s.discard(wi)
                        if not s:
                            pair_where.pop(p, None)
                merged, i = [], 0
                while i < len(ids):
                    if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                word_ids[wi] = merged
                for p, c in Counter(zip(merged, merged[1:])).items():
                    pair_counts[p] += c * freq
                    pair_where.setdefault(p, set()).add(wi)

            if verbose and (m + 1) % 1000 == 0:
                print(f"  merge {m + 1}/{num_merges}: {pair} -> {new_id}")

        specials = {tok: 256 + len(merges) + k for k, tok in enumerate(special_tokens)}
        return cls(merges, specials)

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        ids = list(chunk)
        while len(ids) >= 2:
            best = None
            for i in range(len(ids) - 1):
                r = self._rank.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            _, i = best
            ids[i:i + 2] = [256 + self._rank[(ids[i], ids[i + 1])]]
        return ids

    def _split_special(self, text: str):
        if not self.special_tokens:
            yield text, False
            return
        pattern = "(" + "|".join(
            re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)
        ) + ")"
        for part in re.split(pattern, text):
            if part:
                yield part, part in self.special_tokens

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for part, is_special in self._split_special(text):
            if is_special:
                out.append(self.special_tokens[part])
            else:
                for m in self.PRETOKEN_PATTERN.finditer(part):
                    out.extend(self._encode_chunk(m.group().encode("utf-8")))
        return out

    def decode(self, ids: list[int]) -> str:
        parts = [
            self._special_inverse[i].encode("utf-8") if i in self._special_inverse else self.vocab[i]
            for i in ids
        ]
        return b"".join(parts).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "version": 2,
            "pretoken_pattern": self.PRETOKEN_PATTERN.pattern,
            "merges": [[a, b] for (a, b) in self.merges],
            "special_tokens": self.special_tokens,
        }), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PretokenizedBPE":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(a, b): 256 + i for i, (a, b) in enumerate(payload["merges"])}
        return cls(merges, payload.get("special_tokens") or {})
