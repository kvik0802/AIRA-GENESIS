"""Learning-rate schedules, resumable from a saved step."""
from __future__ import annotations

import math

from .config import TrainConfig


def lr_at(step: int, total_steps: int, cfg: TrainConfig) -> float:
    """Warmup + cosine (or warmup-stable-decay). Pure function of the step, so a
    resumed run continues exactly where it stopped - the schedule is never
    restarted by resuming."""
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
