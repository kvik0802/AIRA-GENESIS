"""Independent evaluation for AIRA Genesis v0.2 checkpoints.

Standalone by design: it loads a checkpoint, a tokenizer and a token stream and
computes full-stream token-weighted loss/perplexity plus generation samples. It
does not import the training engine.

Usage:
    python -m aira.v02.evaluate --ckpt runs/v02/best.pt --out runs/v02/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..v03.inference.generate import generate as generate_v03
from ..v03.model.transformer import AIRATransformer as AIRATransformerV2
from ..v03.model.transformer import ModelConfig as ModelConfigV2
from .tokenizer import PretokenizedBPE


@torch.no_grad()
def full_stream_loss(model, bin_path, seq_len, batch_size, device, max_windows=None):
    """Token-weighted cross-entropy over the complete token stream."""
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    windows = (len(data) - 1) // seq_len
    if max_windows:
        windows = min(windows, max_windows)
    total_loss, total_tokens = 0.0, 0
    model.eval()
    for w0 in range(0, windows, batch_size):
        idxs = range(w0, min(w0 + batch_size, windows))
        xs = np.stack([np.asarray(data[i * seq_len:(i + 1) * seq_len], dtype=np.int64) for i in idxs])
        ys = np.stack([np.asarray(data[i * seq_len + 1:(i + 1) * seq_len + 1], dtype=np.int64) for i in idxs])
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            _, loss = model(x, y)
        total_loss += loss.item() * x.numel()
        total_tokens += x.numel()
    mean = total_loss / total_tokens
    return mean, math.exp(min(mean, 20)), total_tokens


@torch.no_grad()
def generate_samples(model, tokenizer, prompt, device, n=3, max_new_tokens=80, seed=1234):
    torch.manual_seed(seed)
    eos = tokenizer.special_tokens.get("<|eos|>")
    samples = {}
    for strategy in ["greedy", "temperature", "top_k", "top_p"]:
        ids = tokenizer.encode(prompt)[-model.cfg.seq_len:]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        if strategy == "greedy":
            out = generate_v03(model, x, max_new_tokens, strategy="greedy", eos_id=eos, repetition_penalty=1.15)
        elif strategy == "temperature":
            out = generate_v03(model, x, max_new_tokens, strategy="temperature", temperature=0.9, eos_id=eos, repetition_penalty=1.15)
        elif strategy == "top_k":
            out = generate_v03(model, x, max_new_tokens, strategy="top_k", temperature=0.9, top_k=40, eos_id=eos, repetition_penalty=1.15)
        else:
            out = generate_v03(model, x, max_new_tokens, strategy="top_p", temperature=0.9, top_p=0.9, eos_id=eos, repetition_penalty=1.15)
        text = tokenizer.decode(out[0].tolist())
        samples[strategy] = text.split("<|eos|>")[0]
    return samples


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="AIRA Genesis v0.2 evaluation")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = ModelConfigV2.from_dict(ckpt["model_config"])
    tcfg = ckpt["train_config"]

    model = AIRATransformerV2(mcfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    tokenizer = PretokenizedBPE.load(Path(tcfg["tokenizer_dir"]) / "tokenizer_v02.json")
    bin_path = Path(tcfg["data_dir"]) / f"{args.split}.bin"

    loss, ppl, n_tokens = full_stream_loss(
        model, bin_path, mcfg.seq_len, args.batch_size, device, args.max_windows
    )
    report = {
        "checkpoint": str(args.ckpt),
        "step": ckpt.get("step"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "split": args.split,
        "parameters": model.num_params(),
        "tokens_evaluated": n_tokens,
        "loss": round(loss, 4),
        "perplexity": round(ppl, 2),
        "bits_per_token": round(loss / math.log(2), 4),
    }
    print(json.dumps(report, indent=2))

    if args.samples:
        samples = generate_samples(model, tokenizer, args.prompt, device,
                                   n=args.samples, max_new_tokens=args.max_new_tokens)
        report["samples"] = samples
        for strategy, text in samples.items():
            print(f"\n--- {strategy} ---\n{text}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nreport written to {args.out}")


if __name__ == "__main__":
    main()
