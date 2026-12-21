"""Train the AIRA Genesis BPE tokenizer on a corpus.

Usage:
    python scripts/train_tokenizer.py --input data/raw/tinyshakespeare.txt \
        --vocab 1024 --out data/tokenizer.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aira.data import collect_sources, join_documents  # noqa: E402
from aira.tokenizer import BPETokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--out", default="data/tokenizer.json")
    ap.add_argument("--special", nargs="*", default=["<|endoftext|>"])
    ap.add_argument("--no-clean", action="store_true")
    args = ap.parse_args()

    docs = collect_sources(args.input)
    text = docs[0] if (len(docs) == 1 and args.no_clean) else join_documents(docs)
    print(f"corpus: {len(text):,} chars from {len(docs)} document(s)")

    tok = BPETokenizer.train(text, vocab_size=args.vocab, special_tokens=args.special, verbose=True)
    tok.save(args.out)
    print(f"tokenizer: vocab {tok.vocab_size} ({len(tok.merges)} merges) -> {args.out}")


if __name__ == "__main__":
    main()
