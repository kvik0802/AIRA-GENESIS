"""SFT data: reasoning tasks -> tokenized examples with prompt-masked labels."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..tasks.format import sft_sequence
from ..tasks.generators import Task

IGNORE_INDEX = -100


@dataclass
class SFTExample:
    input_ids: list[int]
    labels: list[int]
    task_id: str


def build_sft_examples(tasks: list[Task], encode, max_seq_len: int) -> list[SFTExample]:
    """Tokenize tasks; truncate to max_seq_len; drop examples whose answer is cut off."""
    examples = []
    for task in tasks:
        seq = sft_sequence(task, encode)
        ids, labels = seq["input_ids"][:max_seq_len], seq["labels"][:max_seq_len]
        if all(label == IGNORE_INDEX for label in labels):
            continue  # the whole response got truncated away
        examples.append(SFTExample(ids, labels, task.id))
    return examples


def collate(examples: list[SFTExample], pad_id: int, device=None) -> dict[str, torch.Tensor]:
    max_len = max(len(e.input_ids) for e in examples)
    input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), max_len), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), max_len), dtype=torch.long)
    for i, example in enumerate(examples):
        n = len(example.input_ids)
        input_ids[i, :n] = torch.tensor(example.input_ids)
        labels[i, :n] = torch.tensor(example.labels)
        attention_mask[i, :n] = 1
    batch = {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


def masked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over response tokens only (labels == -100 are ignored)."""
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE_INDEX
    )
