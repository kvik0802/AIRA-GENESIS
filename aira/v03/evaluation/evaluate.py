"""Independent evaluation: full-stream, token-weighted, UTF-8-correct BPB.

Rules:
  * Validation is for model selection during training.
  * Test is evaluated ONCE, after the checkpoint is selected - never for tuning.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .metrics import bits_per_byte, bits_per_token, perplexity


@torch.no_grad()
def full_stream_loss(model, bin_path, seq_len, batch_size=16, device="cpu", max_windows=None):
    """Token-weighted cross-entropy over the complete stream."""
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
        _, loss = model(x, y)
        total_loss += loss.item() * x.numel()
        total_tokens += x.numel()
    return {"mean_loss": total_loss / total_tokens, "tokens": total_tokens, "windows": windows}


def evaluate_split(model, data_meta: dict, split: str, seq_len: int, device="cpu", max_windows=None) -> dict:
    info = data_meta[split]
    result = full_stream_loss(model, info["path"], seq_len, device=device, max_windows=max_windows)
    bpb = bits_per_byte(result["mean_loss"], result["tokens"], info["utf8_bytes"])
    return {
        "split": split,
        "loss": round(result["mean_loss"], 4),
        "perplexity": round(perplexity(result["mean_loss"]), 2),
        "bits_per_token": round(bits_per_token(result["mean_loss"]), 4),
        "bits_per_byte": round(bpb, 4),
        "tokens": result["tokens"],
        "utf8_bytes": info["utf8_bytes"],
    }


def verify_data_version(ckpt: dict, data_meta_path: str | Path) -> bool:
    """Check that the checkpoint was trained on the evaluation data's version.

    The training engine records the sha256 of the tokenized meta.json it saw;
    the evaluator refuses silently-mismatched artifacts.
    """
    from ..utils.io import sha256_file

    recorded = (ckpt.get("extra") or {}).get("data_meta_sha256")
    actual = sha256_file(data_meta_path)
    if recorded is None:
        print(f"[eval] warning: checkpoint records no data version; current meta is {actual[:12]}")
        return True
    if recorded != actual:
        raise ValueError(
            "dataset version mismatch: the checkpoint was trained on tokenized data "
            f"{recorded[:12]}... but the evaluation data is {actual[:12]}... "
            "Regenerate the tokenized shards from the same dataset version, or evaluate "
            "with the matching artifact."
        )
    print(f"[eval] data version verified: {actual[:12]}")
    return True


def evaluate_checkpoint(
    ckpt_path: str | Path,
    data_meta_path: str | Path,
    split: str = "validation",
    device: str = "cpu",
    max_windows: int | None = None,
) -> dict:
    from ..model.transformer import AIRATransformer, ModelConfig

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = AIRATransformer(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    data_meta_path = Path(data_meta_path)
    verify_data_version(ckpt, data_meta_path)
    data_meta = json.loads(data_meta_path.read_text(encoding="utf-8"))
    report = evaluate_split(model, data_meta, split, model.cfg.seq_len, device, max_windows)
    report["checkpoint"] = str(ckpt_path)
    report["step"] = ckpt.get("step")
    report["parameters"] = model.num_params()
    return report
