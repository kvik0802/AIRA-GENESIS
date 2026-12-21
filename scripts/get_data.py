"""Fetch a starter corpus for the AIRA Genesis milestone.

Usage:
    python scripts/get_data.py                     # TinyShakespeare
    python scripts/get_data.py --url <url> --out data/raw/mydata.txt
    python scripts/get_data.py --file C:/path/to/corpus.txt
"""
import argparse
import shutil
import urllib.request
from pathlib import Path

SOURCES = {
    "tinyshakespeare": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
        "data/tinyshakespeare/input.txt"
    )
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="tinyshakespeare", choices=sorted(SOURCES))
    ap.add_argument("--url", default=None)
    ap.add_argument("--file", default=None, help="copy a local text file instead")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.file:
        out = Path(args.out or f"data/raw/{Path(args.file).stem}.txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.file, out)
    else:
        url = args.url or SOURCES[args.source]
        out = Path(args.out or f"data/raw/{args.source}.txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, out)
    print(f"saved {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
