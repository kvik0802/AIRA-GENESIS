"""v0.4 reasoning dataset engine tests: generators, verifier, splits, formatting."""
import pytest

from aira.v04.tasks import (
    DatasetConfig, STAGE_GENERATORS, build_reasoning_dataset, curriculum_counts,
    describe, extract_final_answer, format_example, generate_dataset, sft_sequence,
    split_by_template, verify_code, verify_task,
)


def test_every_stage_generates_valid_tasks():
    for stage in STAGE_GENERATORS:
        tasks = generate_dataset({stage: 25}, seed=7)
        assert len(tasks) == 25
        for task in tasks:
            assert task.stage == stage
            assert task.prompt and task.answer and task.solution
            result = verify_task(task, task.solution)
            assert result["passed"], f"{task.id} failed its own solution: {result['detail']}"


def test_wrong_answers_are_rejected():
    tasks = generate_dataset({"R1": 10, "R3": 10}, seed=3)
    for task in tasks:
        assert not verify_task(task, "Final answer: 123456789")["passed"]


def test_final_answer_extraction():
    assert extract_final_answer("work...\nFinal answer: 42") == "42"
    assert extract_final_answer("3x = 21 so x = 7") == "7"


def test_code_verifier():
    ok, _ = verify_code("def solve(xs):\n    return max(xs)", ["assert solve([1, 3, 2]) == 3"])
    assert ok
    bad, detail = verify_code("def solve(xs):\n    return xs[0]", ["assert solve([1, 3, 2]) == 3"])
    assert not bad and detail
    timeout, detail = verify_code("while True:\n    pass", [], timeout=2)
    assert not timeout and detail == "timeout"


def test_split_keeps_templates_together():
    tasks = generate_dataset({"R1": 40, "R2": 20, "R3": 20, "R4": 20, "R7": 10}, seed=11)
    splits = split_by_template(tasks, 0.1, 0.1)
    seen = {}
    for split, items in splits.items():
        if split == "train_heldout":
            continue
        for task in items:
            assert seen.setdefault(task.template, split) == split, "template spans two splits"
    # every family keeps at least one training template -> the skill is learnable
    train_families = {t.family for t in splits["train"]}
    all_families = {t.family for t in tasks}
    assert train_families == all_families
    # the easy tier shares templates with train but no example ids
    heldout_ids = {t.id for t in splits["train_heldout"]}
    assert not heldout_ids & {t.id for t in splits["train"]}
    assert {t.template for t in splits["train_heldout"]} <= {t.template for t in splits["train"]}


def test_reasoning_dataset_end_to_end():
    result = build_reasoning_dataset(DatasetConfig(total_examples=300, seed=5))
    assert result["validation"]["ok"]
    assert set(result["splits"]) == {"train", "train_heldout", "validation", "test"}
    all_ids = [t.id for items in result["splits"].values() for t in items]
    assert len(all_ids) == len(set(all_ids))

    counts = curriculum_counts(300)
    assert sum(counts.values()) == 300
    assert counts["replay"] > 0
    assert "R1" in describe()


def test_sft_loss_mask():
    task = generate_dataset({"R1": 1}, seed=9)[0]
    encode = lambda text: [ord(c) % 300 + 3 for c in text]  # stand-in for a tokenizer
    seq = sft_sequence(task, encode)
    prompt_len = len(encode(format_example(task))) - len(seq["labels"]) + seq["labels"].index(next(l for l in seq["labels"] if l != -100))
    assert seq["labels"][:prompt_len] == [-100] * prompt_len
    assert seq["labels"][prompt_len:] == seq["input_ids"][prompt_len:]
