"""Reasoning dataset engine: generate -> validate -> dedupe -> split.

Splitting is done by TEMPLATE (problem family), never by individual example:
every example of a template lands in exactly one split, so near-identical
problems cannot leak from training into testing.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ...v03.utils.io import sha256_text
from . import curriculum
from .generators import STAGE_GENERATORS, Task, generate_dataset
from .verifier import verify_task


@dataclass
class DatasetConfig:
    total_examples: int = 2_000
    seed: int = 0
    replay_fraction: float = 0.15
    val_fraction: float = 0.10
    test_fraction: float = 0.10
    stage_counts: dict[str, int] | None = None


def validate_tasks(tasks: list[Task]) -> dict:
    """Every task must be solvable by its own recorded solution."""
    problems = []
    seen_ids = set()
    for task in tasks:
        if task.id in seen_ids:
            problems.append(f"duplicate id {task.id}")
        seen_ids.add(task.id)
        result = verify_task(task, task.solution)
        if not result["passed"]:
            problems.append(f"{task.id}: solution does not verify ({result['detail'][:120]})")
    return {"tasks": len(tasks), "problems": problems, "ok": not problems}


def dedupe_tasks(tasks: list[Task]) -> tuple[list[Task], int]:
    seen, unique = set(), []
    for task in tasks:
        key = sha256_text(task.prompt)
        if key in seen:
            continue
        seen.add(key)
        unique.append(task)
    return unique, len(tasks) - len(unique)


def split_by_template(
    tasks: list[Task],
    val_fraction: float = 0.10,
    test_fraction: float = 0.10,
    keep_family_in_train: bool = True,
    train_holdout_fraction: float = 0.05,
) -> dict:
    """Assign whole templates to splits (a template never crosses splits).

    Splitting only by template can hold out an entire SKILL family, which makes
    the evaluation unlearnable by construction (observed: 0% held-out accuracy
    while the model had memorized training templates). With keep_family_in_train
    every family keeps at least one template in training, so held-out templates
    test transfer of a seen skill to a new format.

    A small in-distribution tier (`train_heldout`) holds out examples of SEEN
    templates - the easy tier - separating memorization from transfer.
    """
    by_family: dict[str, set[str]] = defaultdict(set)
    for t in tasks:
        by_family[t.family].add(t.template)

    test_templates: set[str] = set()
    val_templates: set[str] = set()
    hold_index = 0
    for family, templates in sorted(by_family.items()):
        ordered = sorted(templates, key=sha256_text)
        n = len(ordered)
        target = max(1, round(n * (val_fraction + test_fraction)))
        n_hold = min(target, n - 1) if keep_family_in_train else min(target, n)
        for tmpl in ordered[n - n_hold:] if n_hold else []:
            (test_templates if hold_index % 2 == 0 else val_templates).add(tmpl)
            hold_index += 1

    heldout = test_templates | val_templates
    splits = {
        "train": [t for t in tasks if t.template not in heldout],
        "validation": [t for t in tasks if t.template in val_templates],
        "test": [t for t in tasks if t.template in test_templates],
    }

    if train_holdout_fraction > 0:
        train_holdout = []
        for tmpl in sorted({t.template for t in splits["train"]}):
            examples = [t for t in splits["train"] if t.template == tmpl]
            if len(examples) < 2:
                continue  # keep at least one example of every training template
            k = min(len(examples) - 1, max(1, round(len(examples) * train_holdout_fraction)))
            train_holdout.extend(examples[-k:])
        holdout_ids = {t.id for t in train_holdout}
        splits["train_heldout"] = train_holdout
        splits["train"] = [t for t in splits["train"] if t.id not in holdout_ids]

    for name, items in splits.items():
        if not items:
            raise ValueError(f"split {name!r} is empty - add templates or lower the fractions")
    return splits


def build_reasoning_dataset(cfg: DatasetConfig) -> dict:
    counts = cfg.stage_counts or curriculum.curriculum_counts(cfg.total_examples, cfg.replay_fraction)
    reasoning_counts = {k: v for k, v in counts.items() if k in STAGE_GENERATORS}
    tasks = generate_dataset(reasoning_counts, seed=cfg.seed)
    tasks, duplicates = dedupe_tasks(tasks)

    validation = validate_tasks(tasks)
    if not validation["ok"]:
        raise RuntimeError(f"invalid tasks: {validation['problems'][:5]}")

    splits = split_by_template(tasks, cfg.val_fraction, cfg.test_fraction)
    return {
        "config": cfg.__dict__,
        "counts": counts,
        "splits": splits,
        "duplicates_removed": duplicates,
        "validation": validation,
        "statistics": {
            split: {
                "examples": len(items),
                "templates": sorted({t.template for t in items}),
                "stages": sorted({t.stage for t in items}),
            }
            for split, items in splits.items()
        },
    }
