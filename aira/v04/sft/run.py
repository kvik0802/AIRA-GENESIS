"""CLI for v0.4 supervised reasoning training - single GPU or DDP via torchrun.

    python -m aira.v04.sft.run --base-ckpt <v0.3 best.pt> --tokenizer <tokenizer_v03.json> \
        --out-dir <dir> --max-steps 200

    torchrun --nproc_per_node 2 -m aira.v04.sft.run ... (same flags)

The reasoning dataset is regenerated deterministically from --total-examples and
--seed, so every rank builds the same data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ...v03.distributed.ddp import (
    cleanup_distributed, is_main_process, setup_distributed, wrap_model,
)
from ...v03.model import AIRATransformer, ModelConfig
from ...v03.tokenizer.bpe import PretokenizedBPE
from ..tasks.dataset import DatasetConfig, build_reasoning_dataset
from .data import build_sft_examples
from .trainer import SFTConfig, SFTTrainer


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AIRA Genesis v0.4 reasoning SFT")
    ap.add_argument("--base-ckpt", required=True, help="v0.3 checkpoint to start from")
    ap.add_argument("--tokenizer", required=True, help="tokenizer_v03.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total-examples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--eval-tasks", type=int, default=30)
    ap.add_argument("--checkpoint-interval", type=int, default=100)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    ap.add_argument("--resume", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    env = setup_distributed()
    world_size, rank, local_rank = env["world_size"], env["rank"], env["local_rank"]
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    tokenizer = PretokenizedBPE.load(args.tokenizer)
    data = build_reasoning_dataset(DatasetConfig(total_examples=args.total_examples, seed=args.seed))
    splits = data["splits"]
    examples = build_sft_examples(splits["train"], tokenizer.encode, max_seq_len=512)

    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_config"])
    model = AIRATransformer(mcfg)
    model.load_state_dict(ckpt["model"])

    cfg = SFTConfig(
        max_steps=args.max_steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
        lr=args.lr, eval_interval=args.eval_interval, eval_tasks=args.eval_tasks,
        checkpoint_interval=args.checkpoint_interval, max_new_tokens=args.max_new_tokens,
        amp=args.amp, out_dir=args.out_dir,
    )
    trainer = SFTTrainer(model, cfg, examples, eval_tasks=splits["validation"],
                         device=device, world_size=world_size, rank=rank)
    if world_size > 1:
        trainer.model = wrap_model(trainer.model)

    if is_main_process():
        print(f"[v04] world {world_size} | {len(examples)} SFT examples | "
              f"{len(splits['validation'])} held-out eval tasks | {cfg.max_steps} steps")
    report = trainer.fit(tokenizer=tokenizer, resume_from=args.resume)
    if is_main_process():
        print(report)
    cleanup_distributed()


if __name__ == "__main__":
    main()
