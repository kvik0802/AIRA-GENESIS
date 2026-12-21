"""Supervised reasoning training with masked loss, on top of the v0.3 checkpoint.

The loss is computed on solution tokens only. Validation is reasoning accuracy
(verified answers), not loss - a convincing explanation with a wrong answer
counts as a failure.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ...v03.checkpoint.checkpoint import save_checkpoint
from ...v03.training.engine import resolve_amp
from ..evaluation.reasoning import evaluate_reasoning
from .data import SFTExample, collate, masked_cross_entropy


@dataclass
class SFTConfig:
    max_steps: int = 200
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 20
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_tasks: int = 30
    max_new_tokens: int = 200
    checkpoint_interval: int = 100
    log_interval: int = 5
    max_seq_len: int = 512
    seed: int = 1337
    amp: str = "auto"
    out_dir: str = "runs/v04"
    pad_id: int = 0


def lr_at_v04(step: int, total: int, cfg: SFTConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


class SFTTrainer:
    def __init__(self, model, cfg: SFTConfig, examples: list[SFTExample],
                 eval_tasks=(), device: torch.device | None = None,
                 world_size: int = 1, rank: int = 0):
        self.cfg = cfg
        self.examples = examples
        self.eval_tasks = list(eval_tasks)
        self.world_size = world_size
        self.rank = rank
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.model = model.to(self.device)
        self.amp_dtype, needs_scaler = resolve_amp(cfg.amp)
        self.scaler = None
        if needs_scaler:
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except TypeError:
                self.scaler = torch.cuda.amp.GradScaler()
        self.opt = self._build_optimizer()
        self.completed_steps = 0
        self.tokens_processed = 0
        self.best_accuracy = -1.0
        self.metrics: list[dict] = []
        self.experiment_id = time.strftime("v04-%Y%m%d-%H%M%S")

    @property
    def raw_model(self):
        """The model without a DDP wrapper (for evaluation and saving)."""
        return self.model.module if hasattr(self.model, "module") else self.model

    def _build_optimizer(self) -> torch.optim.AdamW:
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "embedding" not in name:
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.cfg.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.cfg.lr, betas=(self.cfg.beta1, self.cfg.beta2),
        )

    def _batch(self, step: int) -> dict:
        g = torch.Generator().manual_seed(self.cfg.seed + step * 7919 + self.rank * 10007)
        idxs = torch.randint(0, len(self.examples), (self.cfg.batch_size,), generator=g).tolist()
        return collate([self.examples[i] for i in idxs], self.cfg.pad_id, self.device)

    def train_step(self, step: int) -> dict:
        lr = lr_at_v04(step, self.cfg.max_steps, self.cfg)
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(self.cfg.grad_accum):
            batch = self._batch(step * self.cfg.grad_accum + micro)
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                enabled=self.amp_dtype is not None):
                logits, _ = self.model(batch["input_ids"])
                loss = masked_cross_entropy(logits, batch["labels"]) / self.cfg.grad_accum
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            total += loss.item()
        if self.scaler is not None:
            self.scaler.unscale_(self.opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        if self.scaler is not None:
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            self.opt.step()
        self.tokens_processed += int(batch["labels"].ne(-100).sum())
        return {"loss": total, "lr": lr, "grad_norm": float(grad_norm)}

    def evaluate(self) -> dict:
        report = evaluate_reasoning(
            self.raw_model, self._tokenizer, self.eval_tasks[: self.cfg.eval_tasks],
            self.device, self.cfg.max_new_tokens,
        )
        return {"accuracy": report["overall_accuracy"], "by_stage": report["by_stage"]}

    _tokenizer = None  # set by fit() when evaluation is enabled

    def fit(self, tokenizer=None, resume_from: str | None = None) -> dict:
        self._tokenizer = tokenizer
        out_dir = Path(self.cfg.out_dir)
        if self.rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "metrics_sft.jsonl"
        start_step = 0
        if resume_from:
            ckpt = torch.load(resume_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model"])
            self.opt.load_state_dict(ckpt["optimizer"])
            if self.scaler and ckpt.get("scaler"):
                self.scaler.load_state_dict(ckpt["scaler"])
            start_step = ckpt.get("step", 0)
            self.best_accuracy = ckpt.get("best_accuracy", -1.0)
            if self.rank == 0:
                print(f"[v04] resumed from {resume_from} at step {start_step}")

        t0 = time.time()
        self.model.train()
        for step in range(start_step, self.cfg.max_steps):
            stats = self.train_step(step)
            self.completed_steps = step + 1
            record = {"step": step, **stats}
            self.metrics.append(record)

            if self.rank == 0 and step % self.cfg.log_interval == 0:
                elapsed = time.time() - t0
                print(f"step {step:>4}/{self.cfg.max_steps} | loss {stats['loss']:.4f} | "
                      f"lr {stats['lr']:.2e} | grad {stats['grad_norm']:.2f} | "
                      f"{self.tokens_processed / max(elapsed, 1e-6):,.0f} tok/s")

            at_end = step == self.cfg.max_steps - 1
            if self.eval_tasks and ((step + 1) % self.cfg.eval_interval == 0 or at_end):
                report = self.evaluate()
                record["accuracy"] = report["accuracy"]
                if self.rank == 0:
                    print(f"eval @ {step + 1}: reasoning accuracy {report['accuracy']:.2%} "
                          f"| {report['by_stage']}")
                    with metrics_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                    if report["accuracy"] > self.best_accuracy:
                        self.best_accuracy = report["accuracy"]
                        save_checkpoint(
                            out_dir / "best_sft.pt", model=self.raw_model, optimizer=self.opt,
                            scaler=self.scaler, step=step + 1,
                            completed_steps=self.completed_steps,
                            tokens_processed=self.tokens_processed,
                            best_val_loss=-self.best_accuracy,
                            train_config=self.cfg, sampler_position=step + 1,
                            extra={"best_reasoning_accuracy": self.best_accuracy},
                        )
            elif self.rank == 0:
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

            if self.rank == 0 and ((step + 1) % self.cfg.checkpoint_interval == 0 or at_end):
                save_checkpoint(
                    out_dir / "latest_sft.pt", model=self.raw_model, optimizer=self.opt,
                    scaler=self.scaler, step=step + 1,
                    completed_steps=self.completed_steps,
                    tokens_processed=self.tokens_processed,
                    best_val_loss=-self.best_accuracy,
                    train_config=self.cfg, sampler_position=step + 1,
                )
            if self.world_size > 1 and dist.is_available() and dist.is_initialized():
                dist.barrier()

        return {
            "experiment_id": self.experiment_id,
            "completed_steps": self.completed_steps,
            "response_tokens_processed": self.tokens_processed,
            "best_reasoning_accuracy": self.best_accuracy,
            "wall_seconds": round(time.time() - t0, 1),
        }
