"""Byte-level BPE tokenizer, trained from scratch.

Inspired by the minbpe design:
  * Base vocabulary = the 256 possible bytes.
  * Training repeatedly merges the most frequent adjacent pair.
  * Encoding applies merges greedily by merge rank using a heap + linked list,
    so it runs in O(n log n) instead of O(n * merges).

The tokenizer is fully reversible: decode(encode(text)) == text for any text.
"""
from __future__ import annotations

import heapq
import json
import re
from pathlib import Path


class BPETokenizer:
    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: dict[str, int] | None = None,
    ):
        self.merges: dict[tuple[int, int], int] = dict(merges or {})
        self.special_tokens: dict[str, int] = dict(special_tokens or {})
        self._rank: dict[tuple[int, int], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        self._special_inverse: dict[int, str] = {
            i: s for s, i in self.special_tokens.items()
        }
        self._build_vocab()

    def _build_vocab(self) -> None:
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), i in self.merges.items():
            self.vocab[i] = self.vocab[a] + self.vocab[b]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    # ------------------------------------------------------------------ train
    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | tuple[str, ...] = (),
        verbose: bool = False,
    ) -> "BPETokenizer":
        special_tokens = list(special_tokens)
        min_vocab = 256 + len(special_tokens)
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be >= {min_vocab}")
        num_merges = vocab_size - min_vocab

        ids = list(text.encode("utf-8"))
        n = len(ids)
        nxt = list(range(1, n)) + [-1]
        prev = [-1] + list(range(0, n - 1))
        alive = [True] * n

        counts: dict[tuple[int, int], int] = {}
        where: dict[tuple[int, int], set[int]] = {}
        for i in range(n - 1):
            pair = (ids[i], ids[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
            where.setdefault(pair, set()).add(i)

        merges: dict[tuple[int, int], int] = {}
        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

        def decrement(pair: tuple[int, int], pos: int) -> None:
            s = where.get(pair)
            if s is not None and pos in s:
                s.discard(pos)
                counts[pair] = counts.get(pair, 0) - 1
                if counts[pair] <= 0:
                    counts.pop(pair, None)
                if not s:
                    where.pop(pair, None)

        def increment(pair: tuple[int, int], pos: int) -> None:
            counts[pair] = counts.get(pair, 0) + 1
            where.setdefault(pair, set()).add(pos)

        for m in range(num_merges):
            if not counts:
                break
            pair = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            new_id = 256 + m
            merges[pair] = new_id
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
            positions = sorted(where.pop(pair))
            counts.pop(pair, None)

            for i in positions:
                if not alive[i]:
                    continue
                j = nxt[i]
                if j == -1 or not alive[j] or ids[i] != pair[0] or ids[j] != pair[1]:
                    continue  # stale position
                p = prev[i]
                if p != -1:
                    decrement((ids[p], ids[i]), p)
                    increment((ids[p], new_id), p)
                k = nxt[j]
                if k != -1:
                    decrement((ids[j], ids[k]), j)
                    increment((new_id, ids[k]), i)
                ids[i] = new_id
                alive[j] = False
                nxt[i] = k
                if k != -1:
                    prev[k] = i
            if verbose and (m + 1) % 500 == 0:
                print(f"  merge {m + 1}/{num_merges}: {pair} -> {new_id}")

        specials = {tok: 256 + len(merges) + k for k, tok in enumerate(special_tokens)}
        return cls(merges, specials)

    # ----------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: bytes) -> list[int]:
        ids = list(chunk)
        n = len(ids)
        if n < 2 or not self._rank:
            return ids
        nxt = list(range(1, n)) + [-1]
        prev = [-1] + list(range(0, n - 1))
        alive = [True] * n
        heap: list[tuple[int, int, int, int]] = []
        for i in range(n - 1):
            r = self._rank.get((ids[i], ids[i + 1]))
            if r is not None:
                heapq.heappush(heap, (r, i, ids[i], ids[i + 1]))
        while heap:
            r, i, a, b = heapq.heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1 or not alive[j] or ids[i] != a or ids[j] != b:
                continue
            ids[i] = 256 + r
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] != -1:
                prev[nxt[j]] = i
            p = prev[i]
            if p != -1:
                rr = self._rank.get((ids[p], ids[i]))
                if rr is not None:
                    heapq.heappush(heap, (rr, p, ids[p], ids[i]))
            k = nxt[i]
            if k != -1:
                rr = self._rank.get((ids[i], ids[k]))
                if rr is not None:
                    heapq.heappush(heap, (rr, i, ids[i], ids[k]))
        out = []
        i = 0
        while i != -1:
            out.append(ids[i])
            i = nxt[i]
        return out

    def _split_special(self, text: str):
        if not self.special_tokens:
            yield text, False
            return
        pattern = "(" + "|".join(
            re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)
        ) + ")"
        for part in re.split(pattern, text):
            if not part:
                continue
            yield part, part in self.special_tokens

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for part, is_special in self._split_special(text):
            if is_special:
                out.append(self.special_tokens[part])
            else:
                out.extend(self._encode_chunk(part.encode("utf-8")))
        return out

    # ----------------------------------------------------------------- decode
    def decode(self, ids: list[int]) -> str:
        parts: list[bytes] = []
        for i in ids:
            if i in self._special_inverse:
                parts.append(self._special_inverse[i].encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    # -------------------------------------------------------------- save/load
    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "merges": [[a, b] for (a, b) in self.merges],
            "special_tokens": self.special_tokens,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(a, b): 256 + i for i, (a, b) in enumerate(payload["merges"])}
        return cls(merges, payload.get("special_tokens") or {})
