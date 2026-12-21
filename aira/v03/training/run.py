"""CLI entry point for v0.3 pretraining - single GPU or DDP via torchrun.

    python -m aira.v03.training.run --data-dir <dir> --out-dir <dir> --token-budget 10000000

    torchrun --nproc_per_node 2 -m aira.v03.training.run \
        --data-dir <dir> --out-dir <dir> --token-budget 10000000

torchrun sets RANK / WORLD_SIZE / LOCAL_RANK; the engine adapts steps and the
token budget to the effective (multi-GPU) batch size.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import torch

from ..distributed.ddp import (
    cleanup_distributed, ddp_environment, is_main_process, setup_distributed, wrap_model,
)
from ..model.transformer import AIRATransformer, MODEL_PRESETS
from ..utils.seeding import seed_everything
from .config import TrainConfig
from .engine import TokenStreams, Trainer


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AIRA Genesis v0.3 pretraining")
    ap.add_argument("--model", default="small", choices=sorted(MODEL_PRESETS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--checkpoint-interval", type=int, default=None)
    ap.add_argument("--early-stop-patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--amp", default=None, choices=["auto", "bf16", "fp16", "off"])
    ap.add_argument("--resume", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    env = setup_distributed()
    world_size, rank, local_rank = env["world_size"], env["rank"], env["local_rank"]
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    mcfg = MODEL_PRESETS[args.model]
    overrides = {}
    if args.vocab_size:
        overrides["vocab_size"] = args.vocab_size
    if args.seq_len:
        overrides["seq_len"] = args.seq_len
    if overrides:
        mcfg = replace(mcfg, **overrides)

    tcfg = TrainConfig(out_dir=args.out_dir)
    for key in ["token_budget", "batch_size", "grad_accum", "lr", "warmup_steps",
                "eval_interval", "checkpoint_interval", "early_stop_patience", "seed", "amp"]:
        value = getattr(args, key)
        if value is not None:
            setattr(tcfg, key, value)

    seed_everything(tcfg.seed)
    streams = TokenStreams(args.data_dir)
    trainer = Trainer(
        AIRATransformer(mcfg), mcfg, tcfg, streams,
        device=device, world_size=world_size, rank=rank,
    )
    if world_size > 1:
        trainer.model = wrap_model(trainer.model)

    if is_main_process():
        print(f"[run] world {world_size} | {mcfg.n_layers}L d{mcfg.d_model} "
              f"| {trainer.raw_model.num_params():,} params | "
              f"{trainer.planned_steps} steps for {tcfg.token_budget:,} tokens")
    trainer.fit(resume_from=args.resume)
    cleanup_distributed()


if __name__ == "__main__":
    main()
