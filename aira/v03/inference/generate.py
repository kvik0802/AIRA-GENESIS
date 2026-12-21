"""Inference: decoding strategies (greedy / temperature / top-k / top-p).

KV caching is a later optimization - correctness first.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(
    model,
    idx: torch.Tensor,
    max_new_tokens: int = 80,
    strategy: str = "top_p",
    temperature: float = 0.9,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    eos_id: int | None = None,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    generated = list(idx[0].tolist())
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.cfg.seq_len:])
        logits = logits[:, -1, :].float()
        if repetition_penalty != 1.0 and generated:
            seen = torch.tensor(sorted(set(generated)), device=logits.device)
            vals = logits[:, seen]
            logits[:, seen] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )
        if strategy == "greedy":
            next_id = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / max(temperature, 1e-6)
            if strategy == "top_k":
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            elif strategy == "top_p":
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                remove = (probs.cumsum(-1) - probs) > top_p
                sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
                logits = torch.full_like(logits, -float("inf")).scatter(1, sorted_idx, sorted_logits)
            next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, next_id], dim=1)
        generated.append(int(next_id))
        if eos_id is not None and int(next_id) == eos_id:
            break
    if was_training:
        model.train()
    return idx
