"""Pretraining engine for AIRA Genesis.

Run with:
    python -m aira.train --config configs/smoke.json
    python -m aira.train --config configs/smoke.json --resume runs/smoke/last.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import TokenDataset
from .tokenizer import BPETokenizer
from .v03.model.transformer import AIRATransformer as GenesisModel
from .v03.model.transformer import ModelConfig


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum: int = 8
    max_steps: int = 5000
    warmup_steps: int = 100
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 32
    ckpt_interval: int = 500
    log_interval: int = 10
    sample_interval: int = 500
    seed: int = 1337
    amp: str = "auto"  # auto | bf16 | fp16 | off
    device: str = "auto"
    train_bin: str = "data/tokens/train.bin"
    val_bin: str = "data/tokens/val.bin"
    tokenizer: str = "data/tokenizer.json"
    out_dir: str = "runs/genesis"
    resume: str | None = None
    dtype: str = "uint16"


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            model=ModelConfig.from_dict(payload.get("model", {})),
            train=TrainConfig(**payload.get("train", {})),
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(1.0, progress)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_amp(name: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Return (autocast dtype, needs grad scaler)."""
    if device.type != "cuda" or name == "off":
        return None, False
    if name == "auto":
        name = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if name == "bf16":
        return torch.bfloat16, False
    if name == "fp16":
        return torch.float16, True
    raise ValueError(f"unknown amp mode: {name}")


def build_optimizer(model: GenesisModel, cfg: TrainConfig) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


class Trainer:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.amp_dtype, self.needs_scaler = resolve_amp(cfg.train.amp, self.device)
        self.out_dir = Path(cfg.train.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "metrics.jsonl"
        self.step = 0
        self.best_val = float("inf")
        self._setup()

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        cfg = self.cfg
        seed_everything(cfg.train.seed)
        self.tokenizer = BPETokenizer.load(cfg.train.tokenizer)
        if self.tokenizer.vocab_size != cfg.model.vocab_size:
            raise ValueError(
                f"tokenizer vocab ({self.tokenizer.vocab_size}) != model vocab "
                f"({cfg.model.vocab_size}); update the model config"
            )
        self.model = GenesisModel(cfg.model).to(self.device)
        self.opt = build_optimizer(self.model, cfg.train)
        self.scaler = None
        if self.needs_scaler:
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except TypeError:  # older torch without device args
                self.scaler = torch.cuda.amp.GradScaler()
        self.train_ds = TokenDataset(cfg.train.train_bin, cfg.model.seq_len, cfg.train.dtype)
        self.val_ds = TokenDataset(cfg.train.val_bin, cfg.model.seq_len, cfg.train.dtype)
        self._log(
            f"model: {self.model.num_params():,} params "
            f"({self.model.num_params(non_embedding=True):,} non-embedding) | "
            f"device: {self.device} | amp: {self.amp_dtype}"
        )
        self._log(
            f"data: {len(self.train_ds)} train windows, {len(self.val_ds)} val windows "
            f"of {cfg.model.seq_len} tokens"
        )
        if cfg.train.resume:
            self.load_checkpoint(cfg.train.resume)

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _log(msg: str) -> None:
        print(f"[aira] {msg}", flush=True)

    def get_batch(self, split: str, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        ds = self.train_ds if split == "train" else self.val_ds
        offset = 0 if split == "train" else 1
        g = torch.Generator().manual_seed(self.cfg.train.seed + step * 7919 + offset)
        idxs = torch.randint(0, len(ds), (self.cfg.train.batch_size,), generator=g)
        xs, ys = zip(*(ds[int(i)] for i in idxs))
        x = torch.stack(xs).to(self.device, non_blocking=True)
        y = torch.stack(ys).to(self.device, non_blocking=True)
        return x, y

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        losses = []
        n = min(self.cfg.train.eval_batches, len(self.val_ds))
        for i in range(n):
            x, y = self.get_batch("val", i)
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_dtype is not None,
            ):
                _, loss = self.model(x, y)
            losses.append(loss.item())
        self.model.train()
        return float(np.mean(losses))

    def sample(self, prompt: str = "ROMEO:") -> str:
        from .v03.inference.generate import generate
        ids = self.tokenizer.encode(prompt)[-self.cfg.model.seq_len:]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = generate(
            self.model, x, max_new_tokens=64, strategy="top_k", top_k=50,
            eos_id=self.tokenizer.special_tokens.get("<|endoftext|>"),
        )
        return self.tokenizer.decode(out[0].tolist())

    # ------------------------------------------------------------ checkpoints
    def save_checkpoint(self, name: str) -> Path:
        path = self.out_dir / name
        payload = {
            "step": self.step,
            "best_val_loss": self.best_val,
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "config": {
                "model": asdict(self.cfg.model),
                "train": asdict(self.cfg.train),
            },
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["optimizer"])
        if self.scaler and ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        self.step = ckpt["step"] + 1  # continue with the next step
        self.best_val = ckpt.get("best_val_loss", float("inf"))
        rng = ckpt.get("rng") or {}
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        self._log(f"resumed from {path} at step {self.step}")

    # ------------------------------------------------------------------- loop
    def train(self) -> None:
        cfg = self.cfg.train
        self.model.train()
        tokens_per_step = cfg.batch_size * cfg.grad_accum * self.cfg.model.seq_len
        start_step = self.step
        t0 = time.time()
        running = None
        for step in range(self.step, cfg.max_steps):
            self.step = step
            lr = lr_at(step, cfg)
            for group in self.opt.param_groups:
                group["lr"] = lr

            self.opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for micro in range(cfg.grad_accum):
                x, y = self.get_batch("train", step * cfg.grad_accum + micro)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_dtype is not None,
                ):
                    _, loss = self.model(x, y)
                loss = loss / cfg.grad_accum
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                loss_sum += loss.item()

            if self.scaler is not None:
                self.scaler.unscale_(self.opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), cfg.grad_clip
            )
            if self.scaler is not None:
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                self.opt.step()

            running = loss_sum if running is None else 0.9 * running + 0.1 * loss_sum
            if step % cfg.log_interval == 0:
                elapsed = time.time() - t0
                record = {
                    "step": step,
                    "loss": round(loss_sum, 4),
                    "loss_ema": round(running, 4),
                    "lr": lr,
                    "grad_norm": float(grad_norm),
                    "tokens_per_sec": round(
                        tokens_per_step * (step - start_step + 1) / max(elapsed, 1e-6), 1
                    ),
                }
                self._log(
                    f"step {step:>5}/{cfg.max_steps} | loss {loss_sum:.4f} "
                    f"(ema {running:.4f}) | lr {lr:.2e} | grad {float(grad_norm):.2f} | "
                    f"{record['tokens_per_sec']:,.0f} tok/s"
                )
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

            if cfg.eval_interval and (step + 1) % cfg.eval_interval == 0:
                val = self.evaluate()
                improved = val < self.best_val
                if improved:
                    self.best_val = val
                self._log(
                    f"eval @ {step}: val_loss {val:.4f} | ppl {math.exp(min(val, 20)):.2f} "
                    f"{'| new best' if improved else ''}"
                )
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "val_loss": val}) + "\n")
                if improved:
                    self.save_checkpoint("best.pt")

            if cfg.sample_interval and (step + 1) % cfg.sample_interval == 0:
                text = self.sample()
                self._log(f"sample @ {step}:\n{text}\n")

            if cfg.ckpt_interval and (step + 1) % cfg.ckpt_interval == 0:
                self.save_checkpoint("last.pt")

        self.save_checkpoint("last.pt")
        self._log(f"done at step {self.step}; checkpoints in {self.out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="AIRA Genesis pretraining")
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    cfg = RunConfig.load(args.config)
    if args.resume:
        cfg.train.resume = args.resume
    if args.device:
        cfg.train.device = args.device
    if args.max_steps:
        cfg.train.max_steps = args.max_steps
    Trainer(cfg).train()


if __name__ == "__main__":
    main()
