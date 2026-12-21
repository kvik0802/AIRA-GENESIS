"""Independent evaluation for AIRA Genesis checkpoints.

Deliberately standalone: it only needs a checkpoint, a tokenizer and a val
token stream. It does not import the training engine.

Run with:
    python -m aira.evaluate --ckpt runs/smoke/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data import TokenDataset
from .tokenizer import BPETokenizer
from .v03.inference.generate import generate
from .v03.model.transformer import AIRATransformer as GenesisModel
from .v03.model.transformer import ModelConfig


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    *,
    batches: int = 50,
    batch_size: int | None = None,
    samples: int = 3,
    prompt: str = "ROMEO:",
    max_new_tokens: int = 80,
    device: str = "auto",
    seed: int = 1234,
    out: str | None = None,
) -> dict:
    dev = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available() else
        ("cpu" if device == "auto" else device)
    )
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["config"]["model"])
    tcfg = ckpt["config"]["train"]

    model = GenesisModel(mcfg)
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()

    tokenizer = BPETokenizer.load(tcfg["tokenizer"])
    val_ds = TokenDataset(tcfg["val_bin"], mcfg.seq_len, tcfg["dtype"])
    bs = batch_size or tcfg["batch_size"]

    losses = []
    n = min(batches, len(val_ds))
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        idxs = torch.randint(0, len(val_ds), (bs,), generator=g)
        xs, ys = zip(*(val_ds[int(i)] for i in idxs))
        x = torch.stack(xs).to(dev)
        y = torch.stack(ys).to(dev)
        _, loss = model(x, y)
        losses.append(loss.item())

    val_loss = float(np.mean(losses))
    report: dict = {
        "checkpoint": str(ckpt_path),
        "step": ckpt.get("step"),
        "device": str(dev),
        "val_loss": round(val_loss, 4),
        "perplexity": round(math.exp(min(val_loss, 20)), 3),
        "bits_per_token": round(val_loss / math.log(2), 4),
    }

    meta_path = Path(tcfg["val_bin"]).parent / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("val_tokens") and meta.get("val_bytes"):
            tokens_per_byte = meta["val_tokens"] / meta["val_bytes"]
            report["bits_per_byte"] = round(
                val_loss / math.log(2) * tokens_per_byte, 4
            )

    torch.manual_seed(seed)
    generations = []
    for _ in range(samples):
        ids = tokenizer.encode(prompt)[-mcfg.seq_len:]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        y = generate(model, x, max_new_tokens=max_new_tokens, strategy="top_k", top_k=50)
        generations.append(tokenizer.decode(y[0].tolist()))
    report["generations"] = generations

    print(json.dumps({k: v for k, v in report.items() if k != "generations"}, indent=2))
    for i, text in enumerate(generations):
        print(f"\n--- sample {i} ---\n{text}")

    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nreport written to {out}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="AIRA Genesis evaluation")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batches", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    evaluate_checkpoint(
        args.ckpt,
        batches=args.batches,
        batch_size=args.batch_size,
        samples=args.samples,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        seed=args.seed,
        out=args.out,
    )


if __name__ == "__main__":
    main()
