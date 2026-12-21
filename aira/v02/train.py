"""AIRA Genesis v0.2 pretraining engine.

Features: AMP (native bf16, else fp16 + grad scaler), gradient accumulation and
clipping, cosine or WSD schedules, token-budget-driven training, full
checkpoint/resume state, and DDP via torchrun.

Single GPU:
    python -m aira.v02.train --model small --token-budget 40000000

Multi GPU (torchrun provides RANK / WORLD_SIZE / LOCAL_RANK):
    torchrun --nproc_per_node 2 -m aira.v02.train --model small --token-budget 40000000
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ..v03.model.transformer import AIRATransformer as AIRATransformerV2
from ..v03.model.transformer import MODEL_PRESETS, ModelConfig as ModelConfigV2


@dataclass
class TrainConfigV2:
    token_budget: int = 25_000_000
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    schedule: str = "cosine"  # cosine | wsd
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    checkpoint_interval: int = 200
    log_interval: int = 10
    early_stop_patience: int = 0  # 0 = disabled; else stop after N evals without improvement
    doc_balanced: bool = True    # sample documents uniformly when doc boundaries exist
    seed: int = 1337
    amp: str = "auto"  # auto | bf16 | fp16 | off
    resume: str | None = None
    out_dir: str = "runs/v02"
    data_dir: str = "aira_genesis/v02/dataset/tokenized"
    tokenizer_dir: str = "aira_genesis/v02/tokenizer"


def native_bf16_supported() -> bool:
    """True only for real bf16 Tensor Core support (not emulation)."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch without the argument
        return torch.cuda.get_device_capability(0)[0] >= 8


def resolve_amp(mode: str) -> tuple[torch.dtype | None, bool]:
    """Return (autocast dtype, needs grad scaler)."""
    if not torch.cuda.is_available() or mode == "off":
        return None, False
    if mode == "auto":
        mode = "bf16" if native_bf16_supported() else "fp16"
    if mode == "bf16":
        return torch.bfloat16, False
    if mode == "fp16":
        return torch.float16, True
    raise ValueError(f"unknown amp mode: {mode}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(step: int, total_steps: int, cfg: TrainConfigV2) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if cfg.schedule == "wsd":
        decay_start = int(total_steps * 0.8)
        if step < decay_start:
            return cfg.lr
        progress = (step - decay_start) / max(1, total_steps - decay_start)
    else:
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    progress = min(1.0, progress)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def tokens_per_step(cfg: TrainConfigV2, world_size: int, seq_len: int) -> int:
    return cfg.batch_size * cfg.grad_accum * seq_len * world_size


def steps_for_budget(cfg: TrainConfigV2, world_size: int, seq_len: int) -> int:
    return max(1, cfg.token_budget // tokens_per_step(cfg, world_size, seq_len))


class TokenStreams:
    """Memmapped uint16 token streams with deterministic per-step batches.

    When document boundaries are available (doc_starts in meta_v02.json) and
    doc_balanced is on, training samples documents uniformly and then a window
    inside the document - so one big book cannot dominate the batch mix.
    """

    SPLITS = ("train", "validation", "test")

    def __init__(self, data_dir: str | Path, doc_balanced: bool = True):
        self.paths = {s: Path(data_dir) / f"{s}.bin" for s in self.SPLITS}
        missing = [s for s, p in self.paths.items() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing token streams: {missing} in {data_dir}")
        self.data = {s: np.memmap(p, dtype=np.uint16, mode="r") for s, p in self.paths.items()}
        self.doc_starts: dict[str, list[int]] = {}
        meta_path = Path(data_dir) / "meta_v02.json"
        if doc_balanced and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for split, info in meta.get("token_files", {}).items():
                starts = info.get("doc_starts")
                if starts and split == "train":
                    self.doc_starts[split] = starts
        print(
            f"[v02] doc-balanced sampling: "
            f"{'on (' + str(len(self.doc_starts['train'])) + ' docs)' if 'train' in self.doc_starts else 'off'}"
        )

    def batch(self, split, step, rank, batch_size, seq_len, seed):
        data = self.data[split]
        g = torch.Generator().manual_seed(
            seed + step * 7919 + rank * 10007 + (0 if split == "train" else 1)
        )
        starts: list[int] = []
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
            assert max_start > 0, f"{split} stream too small"
            starts = torch.randint(0, max_start, (batch_size,), generator=g).tolist()
        xs = np.stack([np.asarray(data[s:s + seq_len], dtype=np.int64) for s in starts])
        ys = np.stack([np.asarray(data[s + 1:s + seq_len + 1], dtype=np.int64) for s in starts])
        return torch.from_numpy(xs), torch.from_numpy(ys)


def build_optimizer(model, cfg: TrainConfigV2) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embedding" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
    )


def evaluate(model, streams, cfg, mcfg, device, amp_dtype) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for i in range(cfg.eval_batches):
            x, y = streams.batch("validation", i, 0, cfg.batch_size, mcfg.seq_len, cfg.seed)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, loss = model(x, y)
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(raw_model, opt, scaler, step, best_val, mcfg, tcfg, path) -> None:
    payload = {
        "step": step,
        "best_val_loss": best_val,
        "model": raw_model.state_dict(),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "model_config": mcfg.to_dict(),
        "train_config": asdict(tcfg),
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    torch.save(payload, path)


def load_checkpoint(path, raw_model, opt, scaler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    if scaler and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    rng = ckpt.get("rng") or {}
    if rng.get("torch") is not None:
        torch.set_rng_state(rng["torch"].cpu())
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    if rng.get("numpy") is not None:
        np.random.set_state(rng["numpy"])
    if rng.get("python") is not None:
        random.setstate(rng["python"])
    return ckpt


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AIRA Genesis v0.2 pretraining")
    ap.add_argument("--model", default="small", choices=sorted(MODEL_PRESETS))
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--schedule", default=None, choices=["cosine", "wsd"])
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--checkpoint-interval", type=int, default=None)
    ap.add_argument("--log-interval", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--amp", default=None, choices=["auto", "bf16", "fp16", "off"])
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--early-stop-patience", type=int, default=None)
    ap.add_argument("--no-doc-balanced", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--tokenizer-dir", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    mcfg = MODEL_PRESETS[args.model]
    if args.dropout is not None:
        from dataclasses import replace
        mcfg = replace(mcfg, dropout=args.dropout)
    tcfg = TrainConfigV2()
    for key in ["token_budget", "batch_size", "grad_accum", "lr", "min_lr", "warmup_steps",
                "schedule", "eval_interval", "checkpoint_interval", "log_interval", "seed",
                "amp", "early_stop_patience", "resume", "out_dir", "data_dir", "tokenizer_dir"]:
        value = getattr(args, key.replace("-", "_"))
        if value is not None:
            setattr(tcfg, key, value)
    if args.no_doc_balanced:
        tcfg.doc_balanced = False

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = rank == 0
    if world_size > 1:
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    seed_everything(tcfg.seed)  # identical init on every rank; data differs by rank offset
    model = AIRATransformerV2(mcfg).to(device)
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    raw_model = model.module if world_size > 1 else model

    opt = build_optimizer(raw_model, tcfg)
    amp_dtype, needs_scaler = resolve_amp(tcfg.amp)
    scaler = None
    if needs_scaler:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except TypeError:  # older torch
            scaler = torch.cuda.amp.GradScaler()

    streams = TokenStreams(tcfg.data_dir, doc_balanced=tcfg.doc_balanced)
    steps = steps_for_budget(tcfg, world_size, mcfg.seq_len)
    out_dir = Path(tcfg.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    start_step, best_val = 0, float("inf")
    if tcfg.resume:
        ckpt = load_checkpoint(tcfg.resume, raw_model, opt, scaler, device)
        start_step, best_val = ckpt["step"], ckpt.get("best_val_loss", float("inf"))
        if is_main:
            print(f"[v02] resumed from {tcfg.resume} at step {start_step}")

    if is_main:
        print(f"[v02] model {args.model}: {raw_model.num_params():,} params | "
              f"world {world_size} | amp {amp_dtype} | steps {steps} "
              f"({tcfg.token_budget:,} tokens)")
        if start_step == 0:
            save_checkpoint(raw_model, opt, scaler, 0, best_val, mcfg, tcfg, out_dir / "initial.pt")
    if world_size > 1:
        dist.barrier()

    metrics_path = out_dir / "metrics.jsonl"
    model.train()
    t0 = time.time()
    no_improve = 0
    for step in range(start_step, steps):
        lr = lr_at(step, steps, tcfg)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(tcfg.grad_accum):
            x, y = streams.batch("train", step * tcfg.grad_accum + micro, rank,
                                 tcfg.batch_size, mcfg.seq_len, tcfg.seed)
            x, y = x.to(device), y.to(device)
            sync_ctx = (
                model.no_sync()
                if world_size > 1 and micro < tcfg.grad_accum - 1
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    _, loss = model(x, y)
                loss = loss / tcfg.grad_accum
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            total += loss.item()

        if scaler is not None:
            scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if is_main and step % tcfg.log_interval == 0:
            elapsed = time.time() - t0
            tps = tokens_per_step(tcfg, world_size, mcfg.seq_len) * (step - start_step + 1) / max(elapsed, 1e-6)
            record = {"step": step, "train_loss": round(total, 4), "lr": lr,
                      "grad_norm": float(grad_norm), "tokens_per_sec": round(tps, 1)}
            print(f"step {step:>5}/{steps} | loss {total:.4f} | lr {lr:.2e} | "
                  f"grad {float(grad_norm):.2f} | {tps:,.0f} tok/s")
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        at_end = step == steps - 1
        if (step + 1) % tcfg.eval_interval == 0 or at_end:
            # every rank evaluates so all ranks make identical early-stop decisions
            val = evaluate(raw_model, streams, tcfg, mcfg, device, amp_dtype)
            if world_size > 1:
                t = torch.tensor([val], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
                val = t.item()
            if val < best_val:
                best_val = val
                no_improve = 0
                if is_main:
                    save_checkpoint(raw_model, opt, scaler, step + 1, best_val, mcfg, tcfg,
                                    out_dir / "best.pt")
            else:
                no_improve += 1
            if is_main:
                suffix = f" | no improvement {no_improve}" if no_improve else " | new best"
                print(f"eval @ {step}: val_loss {val:.4f} | ppl {math.exp(min(val, 20)):.1f}{suffix}")
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "val_loss": val}) + "\n")
            if tcfg.early_stop_patience > 0 and no_improve >= tcfg.early_stop_patience:
                if is_main:
                    print(f"[v02] early stop: no validation improvement for "
                          f"{tcfg.early_stop_patience} evaluations")
                break

        if is_main and ((step + 1) % tcfg.checkpoint_interval == 0 or at_end):
            save_checkpoint(raw_model, opt, scaler, step + 1, best_val, mcfg, tcfg,
                            out_dir / "latest.pt")

    if is_main:
        print(f"[v02] done: {steps} steps, best val {best_val:.4f}, checkpoints in {out_dir}")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
