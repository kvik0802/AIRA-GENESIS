"""Reasoning evaluation: generate an answer, verify it independently."""
from __future__ import annotations

import re

import torch

from ..tasks.format import format_prompt
from ..tasks.generators import Task
from ..tasks.verifier import verify_task

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.S)


def extract_code(text: str) -> str:
    m = CODE_BLOCK_RE.search(text)
    return m.group(1).strip() if m else text.strip()


@torch.no_grad()
def generate_answer(model, tokenizer, task: Task, device, max_new_tokens: int = 200) -> str:
    from ...v03.inference.generate import generate as generate_tokens

    prompt_ids = tokenizer.encode(format_prompt(task))[-model.cfg.seq_len:]
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = generate_tokens(
        model, x, max_new_tokens=max_new_tokens, strategy="greedy",
        eos_id=tokenizer.special_tokens.get("<|eos|>"),
    )
    # Verify ONLY the generated continuation - the prompt itself contains numbers.
    generated = out[0, len(prompt_ids):].tolist()
    text = tokenizer.decode(generated).split("<|eos|>")[0]
    return extract_code(text) if task.verifier == "code" else text


def _aggregate(results: list[dict], key: str) -> dict:
    groups: dict[str, list[bool]] = {}
    for r in results:
        groups.setdefault(r[key], []).append(r["passed"])
    return {k: round(sum(v) / len(v), 4) for k, v in sorted(groups.items())}


def evaluate_reasoning(model, tokenizer, tasks: list[Task], device, max_new_tokens: int = 200) -> dict:
    """Score a model on tasks by checking final answers / running tests."""
    was_training = model.training
    model.eval()
    results = []
    for task in tasks:
        output = generate_answer(model, tokenizer, task, device, max_new_tokens)
        verdict = verify_task(task, output)
        results.append({**verdict, "stage": task.stage, "output": output[:400]})
    if was_training:
        model.train()
    return {
        "tasks": len(results),
        "overall_accuracy": round(sum(r["passed"] for r in results) / max(len(results), 1), 4),
        "by_stage": _aggregate(results, "stage"),
        "by_template": _aggregate(results, "template"),
        "results": results,
    }


def evaluate_regression(model, data_meta_path, split: str = "validation", device="cpu") -> dict:
    """General-language check on the v0.3 corpus (detects forgetting after SFT)."""
    import json
    from pathlib import Path

    from ...v03.evaluation.evaluate import evaluate_split

    meta = json.loads(Path(data_meta_path).read_text(encoding="utf-8"))
    return evaluate_split(model, meta, split, model.cfg.seq_len, device)
