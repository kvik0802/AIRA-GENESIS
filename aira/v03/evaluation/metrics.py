"""Evaluation metrics with tokenizer-independent units.

Bits per byte uses the ACTUAL UTF-8 byte count of the text - character counts
are wrong for Unicode corpora.
"""
from __future__ import annotations

import math


def perplexity(mean_loss_nats: float) -> float:
    return math.exp(min(mean_loss_nats, 20.0))


def bits_per_token(mean_loss_nats: float) -> float:
    return mean_loss_nats / math.log(2)


def bits_per_byte(mean_loss_nats: float, tokens: int, utf8_bytes: int) -> float:
    """BPB = total NLL in bits / number of UTF-8 bytes."""
    if utf8_bytes <= 0:
        raise ValueError("utf8_bytes must be positive")
    if tokens <= 0:
        raise ValueError("tokens must be positive")
    return mean_loss_nats * tokens / math.log(2) / utf8_bytes
