"""Curriculum engine: progressive reasoning stages R1-R8.

The curriculum controls how much of each stage is trained and in what order,
plus replay of general language so reasoning training does not destroy what the
v0.3 pretraining learned.
"""
from __future__ import annotations

STAGES = [
    {"stage": "R1", "name": "Basic operations", "weight": 1.0},
    {"stage": "R2", "name": "Pattern reasoning", "weight": 1.0},
    {"stage": "R3", "name": "Symbolic reasoning", "weight": 1.0},
    {"stage": "R4", "name": "Logical reasoning", "weight": 1.0},
    {"stage": "R5", "name": "Multi-step problems", "weight": 1.2},
    {"stage": "R6", "name": "Algorithmic reasoning", "weight": 1.2},
    {"stage": "R7", "name": "Programming", "weight": 1.2},
    {"stage": "R8", "name": "Verification", "weight": 0.8},
]

DEFAULT_REPLAY_FRACTION = 0.15  # general language mixed into every batch


def stage_order() -> list[str]:
    return [s["stage"] for s in STAGES]


def difficulty_scale(stage: str, progress: float) -> float:
    """How hard examples may get: ramps up as training progresses (0..1)."""
    idx = stage_order().index(stage)
    stage_floor = idx / len(STAGES)
    return min(1.0, 0.2 + 0.8 * max(progress, stage_floor))


def curriculum_counts(total_examples: int, replay_fraction: float = DEFAULT_REPLAY_FRACTION) -> dict:
    """Split a total example budget over the stages by weight (+ replay share)."""
    reasoning_total = int(total_examples * (1 - replay_fraction))
    weights = {s["stage"]: s["weight"] for s in STAGES}
    normalized = sum(weights.values())
    counts = {stage: int(reasoning_total * w / normalized) for stage, w in weights.items()}
    counts["replay"] = total_examples - sum(counts.values())
    return counts


def describe() -> str:
    lines = [f"{'stage':>4}  {'category':<28} weight"]
    for s in STAGES:
        lines.append(f"{s['stage']:>4}  {s['name']:<28} {s['weight']}")
    return "\n".join(lines)
