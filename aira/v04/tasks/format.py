"""SFT formatting: task -> (prompt, response) token sequences with loss masking.

The model is trained on the response only; prompt tokens are masked out of the
loss (label -100), so it learns to produce solutions, not to re-read questions.
"""
from __future__ import annotations

from .generators import Task


def format_prompt(task: Task) -> str:
    return f"<|bos|>Task ({task.stage}): {task.prompt}\nSolution:"


def format_response(task: Task) -> str:
    if task.verifier == "code":
        return f"\n```python\n{task.solution}\n```\n<|eos|>"
    return f"\n{task.solution}\n<|eos|>"


def format_example(task: Task) -> str:
    return format_prompt(task) + format_response(task)


def sft_sequence(task: Task, encode) -> dict:
    """encode: text -> list[int]. Returns input_ids and labels (-100 = masked)."""
    prompt_ids = encode(format_prompt(task))
    response_ids = encode(format_response(task))
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    return {"input_ids": input_ids, "labels": labels, "task_id": task.id}
