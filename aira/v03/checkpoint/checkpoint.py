"""Checkpoint engine: complete, resumable training state.

A checkpoint is not just weights. It carries optimizer, scaler, step, token
accounting, best validation loss, configurations, sampler position and RNG
state - so a resumed run is the same experiment, not a lookalike.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def _rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _restore_rng(state: dict) -> None:
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("python") is not None:
        random.setstate(state["python"])


def save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    scaler=None,
    step: int,
    completed_steps: int | None = None,
    tokens_processed: int = 0,
    best_val_loss: float = float("inf"),
    model_config=None,
    train_config=None,
    sampler_position: int | None = None,
    extra: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "aira-v03",
        "step": step,
        "completed_steps": completed_steps if completed_steps is not None else step,
        "tokens_processed": tokens_processed,
        "best_val_loss": best_val_loss,
        "sampler_position": sampler_position if sampler_position is not None else step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "model_config": model_config.to_dict() if hasattr(model_config, "to_dict") else model_config,
        "train_config": train_config.to_dict() if hasattr(train_config, "to_dict") else train_config,
        "rng": _rng_state(),
        "extra": extra or {},
    }
    # Atomic write: a preempted session can never leave a half-written checkpoint.
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic rename on the same filesystem
    return path


def load_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    scaler=None,
    device: torch.device | str = "cpu",
    restore_rng: bool = True,
) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng:
        _restore_rng(ckpt.get("rng") or {})
    return ckpt
