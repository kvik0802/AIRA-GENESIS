"""Clean the corpus, split train/val, and tokenize into binary token streams.

Usage:
    python scripts/prepare_data.py --input data/raw/tinyshakespeare.txt \
        --tokenizer data/tokenizer.json --out-dir data/tokens
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aira.data import (  # noqa: E402
    collect_sources,
    join_documents,
    split_train_val,
    write_tokens,
)
from aira.tokenizer import BPETokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out-dir", default="data/tokens")
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--dedupe-lines", action="store_true")
    args = ap.parse_args()

    docs = collect_sources(args.input, dedupe_lines=args.dedupe_lines)
    text = join_documents(docs)
    n_bytes = len(text.encode("utf-8"))
    print(f"corpus: {len(text):,} chars / {n_bytes:,} bytes from {len(docs)} document(s)")

    train_text, val_text = split_train_val(text, args.val_ratio)
    tok = BPETokenizer.load(args.tokenizer)
    out = Path(args.out_dir)
    n_train = write_tokens(tok, train_text, out / "train.bin")
    n_val = write_tokens(tok, val_text, out / "val.bin")

    meta = {
        "tokenizer": str(args.tokenizer),
        "vocab_size": tok.vocab_size,
        "train_tokens": n_train,
        "val_tokens": n_val,
        "train_bytes": len(train_text.encode("utf-8")),
        "val_bytes": len(val_text.encode("utf-8")),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"tokens written to {out}/train.bin and {out}/val.bin")


if __name__ == "__main__":
    main()
