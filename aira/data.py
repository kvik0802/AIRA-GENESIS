"""Dataset collection, cleaning and packing pipeline."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

EOT = "<|endoftext|>"
TEXT_SUFFIXES = {".txt", ".md", ".text", ".jsonl"}


def clean_text(
    text: str,
    *,
    max_line_len: int = 10_000,
    dedupe_lines: bool = False,
) -> str:
    """Normalize raw text into a clean training corpus."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    # Drop control characters except newline and tab.
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C"
    )
    lines = []
    seen = set()
    for line in text.split("\n"):
        line = line.rstrip()
        if len(line) > max_line_len:
            continue
        if dedupe_lines:
            if line in seen:
                continue
            seen.add(line)
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def collect_sources(paths: list[str | Path], *, dedupe_lines: bool = False) -> list[str]:
    """Read every text file under the given paths and return cleaned documents."""
    docs: list[str] = []
    for raw_path in paths:
        p = Path(raw_path)
        files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
        for f in files:
            if f.suffix.lower() not in TEXT_SUFFIXES:
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
            docs.append(clean_text(text, dedupe_lines=dedupe_lines))
    return docs


def join_documents(docs: list[str]) -> str:
    """Concatenate documents separated by the end-of-text marker."""
    return f"{EOT}\n".join(doc for doc in docs if doc.strip()) + "\n"


def split_train_val(text: str, val_ratio: float = 0.02) -> tuple[str, str]:
    """Split at a line boundary so documents are not cut mid-line."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    cut = int(len(text) * (1.0 - val_ratio))
    if cut > 0 and text[cut - 1] == "\n":
        boundary = cut
    else:
        nl = text.find("\n", cut)
        boundary = len(text) if nl == -1 else nl + 1
    return text[:boundary], text[boundary:]


def write_tokens(tokenizer, text: str, out_path: str | Path) -> int:
    """Tokenize text and write a raw token stream for memmap loading."""
    if tokenizer.vocab_size >= 2**16:
        raise ValueError("vocabulary too large for uint16 storage")
    ids = tokenizer.encode(text)
    arr = np.asarray(ids, dtype=np.uint16)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_path)
    return len(ids)


class TokenDataset(Dataset):
    """Non-overlapping context windows over a raw token stream."""

    def __init__(self, bin_path: str | Path, seq_len: int, dtype: str = "uint16"):
        self.data = np.memmap(bin_path, dtype=np.dtype(dtype), mode="r")
        self.seq_len = seq_len
        if len(self.data) < seq_len + 1:
            raise ValueError(
                f"{bin_path} has {len(self.data)} tokens, need at least {seq_len + 1}"
            )

    def __len__(self) -> int:
        return (len(self.data) - 1) // self.seq_len

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = i * self.seq_len
        chunk = np.asarray(self.data[start: start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
