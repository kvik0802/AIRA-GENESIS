"""v0.3 training engine with exact token accounting.

Accounting rules (fixing the v0.2 issue):
  * planned_steps and completed_steps are tracked separately.
  * tokens_processed counts only optimizer steps that actually ran.
  * early stopping reports "stopped", never the planned total as if it ran.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ..checkpoint.checkpoint import load_checkpoint, save_checkpoint
from ..model.transformer import AIRATransformer, ModelConfig
from .config import TrainConfig
from .scheduler import lr_at


def native_bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch
        return torch.cuda.get_device_capability(0)[0] >= 8


def resolve_amp(mode: str) -> tuple[torch.dtype | None, bool]:
    if not torch.cuda.is_available() or mode == "off":
        return None, False
    if mode == "auto":
        mode = "bf16" if native_bf16_supported() else "fp16"
    if mode == "bf16":
        return torch.bfloat16, False
    return torch.float16, True


class TokenStreams:
    """Memmapped uint16 streams; deterministic per-step batches; document-balanced."""

    SPLITS = ("train", "validation", "test")

    def __init__(self, data_dir: str | Path, doc_balanced: bool = True):
        self.paths = {s: Path(data_dir) / f"{s}.bin" for s in self.SPLITS}
        missing = [s for s, p in self.paths.items() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing token streams: {missing} in {data_dir}")
        self.data = {s: np.memmap(p, dtype=np.uint16, mode="r") for s, p in self.paths.items()}
        self.doc_starts: dict[str, list[int]] = {}
        meta_path = Path(data_dir) / "meta.json"
        if doc_balanced and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for split, info in meta.items():
                if split == "train" and info.get("doc_starts"):
                    self.doc_starts[split] = info["doc_starts"]

    def batch(self, split, step, rank, batch_size, seq_len, seed):
        data = self.data[split]
        g = torch.Generator().manual_seed(
            seed + step * 7919 + rank * 10007 + (0 if split == "train" else 1)
        )
        starts = []
        doc_starts = self.doc_starts.get(split)
        if doc_starts:
            doc_ends = doc_starts[1:] + [len(data)]
            picks = torch.randint(0, len(doc_starts), (batch_size,), generator=g).tolist()
            for d in picks:
                lo, hi = doc_starts[d], doc_ends[d]
                span = max(1, hi - lo - seq_len)
                starts.append(lo + int(torch.rand(1, generator=g).item() * span))
        else:
            max_start = len(data) - seq_len - 1
            if max_start <= 0:
                raise ValueError(f"{split} stream too small ({len(data)} tokens)")
            starts = torch.randint(0, max_start, (batch_size,), generator=g).tolist()
        xs = np.stack([np.asarray(data[s:s + seq_len], dtype=np.int64) for s in starts])
        ys = np.stack([np.asarray(data[s + 1:s + seq_len + 1], dtype=np.int64) for s in starts])
        return torch.from_numpy(xs), torch.from_numpy(ys)


class Trainer:
    def __init__(
        self,
        model: AIRATransformer,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        streams: TokenStreams,
        device: torch.device | None = None,
        world_size: int = 1,
        rank: int = 0,
    ):
        self.model_cfg = model_cfg
        self.cfg = train_cfg
        self.streams = streams
        self.world_size = world_size
        self.rank = rank
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.model = model.to(self.device)
        self.amp_dtype, needs_scaler = resolve_amp(train_cfg.amp)
        self.scaler = None
        if needs_scaler:
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except TypeError:
                self.scaler = torch.cuda.amp.GradScaler()
        self.opt = self._build_optimizer()
        self.planned_steps = train_cfg.planned_steps(world_size, model_cfg.seq_len)
        self.completed_steps = 0
        self.tokens_processed = 0
        self.best_val = float("inf")
        self.metrics: list[dict] = []
        self.stop_reason = "running"
        self.experiment_id = time.strftime("v03-%Y%m%d-%H%M%S")

    @property
    def raw_model(self) -> AIRATransformer:
        """The model without a DDP wrapper (for saving and evaluation)."""
        return self.model.module if hasattr(self.model, "module") else self.model

    def _extra_metadata(self) -> dict:
        """Version hashes recorded in every checkpoint (dataset provenance)."""
        from ..utils.io import sha256_file

        meta_path = Path(self.streams.paths["train"]).parent / "meta.json"
        return {"data_meta_sha256": sha256_file(meta_path)} if meta_path.exists() else {}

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

    def autocast(self):
        return torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
        )

    def train_step(self, step: int) -> dict:
        lr = lr_at(step, self.planned_steps, self.cfg)
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(self.cfg.grad_accum):
            x, y = self.streams.batch(
                "train", step * self.cfg.grad_accum + micro, self.rank,
                self.cfg.batch_size, self.model_cfg.seq_len, self.cfg.seed,
            )
            x, y = x.to(self.device), y.to(self.device)
            with self.autocast():
                _, loss = self.model(x, y)
            loss = loss / self.cfg.grad_accum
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
        return {"loss": total, "lr": lr, "grad_norm": float(grad_norm)}

    @torch.no_grad()
    def evaluate(self) -> float:
        self.raw_model.eval()
        losses = []
        for i in range(self.cfg.eval_batches):
            x, y = self.streams.batch(
                "validation", i, 0, self.cfg.batch_size, self.model_cfg.seq_len, self.cfg.seed
            )
            x, y = x.to(self.device), y.to(self.device)
            with self.autocast():
                _, loss = self.raw_model(x, y)
            losses.append(loss.item())
        self.model.train()
        return float(np.mean(losses))

    def fit(self, resume_from: str | Path | None = None) -> dict:
        out_dir = Path(self.cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "metrics.jsonl"
        start_step = 0
        no_improve = 0

        if resume_from:
            ckpt = load_checkpoint(resume_from, self.model, self.opt, self.scaler, self.device)
            start_step = ckpt["step"]
            self.completed_steps = ckpt.get("completed_steps", start_step)
            self.tokens_processed = ckpt.get("tokens_processed", 0)
            self.best_val = ckpt.get("best_val_loss", float("inf"))
            print(f"[train] resumed at step {start_step} "
                  f"({self.tokens_processed:,} tokens processed so far)")

        t0 = time.time()
        self.model.train()
        for step in range(start_step, self.planned_steps):
            stats = self.train_step(step)
            self.completed_steps = step + 1
            self.tokens_processed += self.cfg.tokens_per_step(self.world_size, self.model_cfg.seq_len)
            record = {"step": step, **stats}
            self.metrics.append(record)

            if (step + 1) % self.cfg.log_interval == 0:
                elapsed = time.time() - t0
                done_steps = step + 1 - start_step
                if self.rank == 0:
                    print(f"step {step + 1:>5}/{self.planned_steps} | loss {stats['loss']:.4f} | "
                          f"lr {stats['lr']:.2e} | grad {stats['grad_norm']:.2f} | "
                          f"{self.tokens_processed / max(elapsed, 1e-6):,.0f} tok/s")

            at_planned_end = step == self.planned_steps - 1
            if (step + 1) % self.cfg.eval_interval == 0 or at_planned_end:
                val = self.evaluate()
                if self.world_size > 1 and dist.is_available() and dist.is_initialized():
                    # identical validation value on every rank -> identical decisions
                    t = torch.tensor([val], device=self.device)
                    dist.all_reduce(t, op=dist.ReduceOp.AVG)
                    val = t.item()
                record["val_loss"] = val
                improved = val < self.best_val
                if improved:
                    self.best_val = val
                    no_improve = 0
                    if self.rank == 0:
                        save_checkpoint(
                            out_dir / "best.pt", model=self.raw_model, optimizer=self.opt,
                            scaler=self.scaler, step=step + 1,
                            completed_steps=self.completed_steps,
                            tokens_processed=self.tokens_processed,
                            best_val_loss=self.best_val, model_config=self.model_cfg,
                            train_config=self.cfg, sampler_position=step + 1,
                            extra=self._extra_metadata(),
                        )
                else:
                    no_improve += 1
                if self.rank == 0:
                    print(f"eval @ {step + 1}: val_loss {val:.4f} | ppl {math.exp(min(val, 20)):.1f}"
                          f"{' | new best' if improved else f' | no improvement {no_improve}'}")
                    with metrics_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                if self.cfg.early_stop_patience > 0 and no_improve >= self.cfg.early_stop_patience:
                    self.stop_reason = "early_stop"
                    if self.rank == 0:
                        print(f"[train] early stop: no validation improvement for "
                              f"{self.cfg.early_stop_patience} evaluations")
                    break
            elif self.rank == 0:
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

            if (step + 1) % self.cfg.checkpoint_interval == 0 or at_planned_end:
                if self.rank == 0:
                    save_checkpoint(
                        out_dir / "latest.pt", model=self.raw_model, optimizer=self.opt,
                        scaler=self.scaler, step=step + 1,
                        completed_steps=self.completed_steps,
                        tokens_processed=self.tokens_processed,
                        best_val_loss=self.best_val, model_config=self.model_cfg,
                        train_config=self.cfg, sampler_position=step + 1,
                        extra=self._extra_metadata(),
                    )
                if self.world_size > 1 and dist.is_available() and dist.is_initialized():
                    # all ranks agree the checkpoint is complete before continuing
                    dist.barrier()

        if self.stop_reason == "running":
            self.stop_reason = "completed"
        report = self.accounting(wall_seconds=time.time() - t0)
        print("\n" + json.dumps(report, indent=2))
        return report

    def accounting(self, wall_seconds: float | None = None) -> dict:
        # Explicitly distinguish per-GPU and GLOBAL token counts. The planned
        # budget and the consumed fraction must use the same global definition.
        per_gpu_per_step = self.cfg.tokens_per_step(1, self.model_cfg.seq_len)
        global_per_step = self.cfg.tokens_per_step(self.world_size, self.model_cfg.seq_len)
        planned_tokens = self.planned_steps * global_per_step
        return {
            "experiment_id": self.experiment_id,
            "world_size": self.world_size,
            "stop_reason": self.stop_reason,
            "tokens_per_gpu_per_step": per_gpu_per_step,
            "global_tokens_per_step": global_per_step,
            "planned_steps": self.planned_steps,
            "completed_steps": self.completed_steps,
            "tokens_planned": planned_tokens,
            "tokens_processed": self.tokens_processed,
            "consumed_fraction": round(self.tokens_processed / max(planned_tokens, 1), 4),
            "best_val_loss": round(self.best_val, 4),
            "wall_seconds": round(wall_seconds, 1) if wall_seconds is not None else None,
        }
