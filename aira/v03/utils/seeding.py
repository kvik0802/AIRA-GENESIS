"""Seeding helpers - rank-aware for DDP."""
from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int, rank: int = 0, deterministic: bool = False) -> None:
    """Seed all RNGs. Pass the same rank-independent base seed for identical
    weights across ranks; data order is offset by rank inside samplers."""
    del rank  # kept in the signature for call sites that pass it
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)
