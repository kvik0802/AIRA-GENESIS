"""Training configuration for v0.3."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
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
    early_stop_patience: int = 3
    seed: int = 1337
    amp: str = "auto"  # auto | bf16 | fp16 | off
    out_dir: str = "experiments/v03"

    def tokens_per_step(self, world_size: int, seq_len: int) -> int:
        return self.batch_size * self.grad_accum * seq_len * world_size

    def planned_steps(self, world_size: int, seq_len: int) -> int:
        return max(1, self.token_budget // self.tokens_per_step(world_size, seq_len))

    def to_dict(self) -> dict:
        return asdict(self)
