"""v0.4 SFT tests: masking, collation, learning, and the reasoning evaluator."""
import json

import torch

from aira.v03.model import AIRATransformer, ModelConfig
from aira.v04.evaluation import evaluate_reasoning, extract_code
from aira.v04.sft import (
    SFTConfig, SFTTrainer, build_sft_examples, collate, masked_cross_entropy,
)
from aira.v04.tasks import generate_dataset


class FakeTokenizer:
    """Byte-ish stand-in tokenizer for tests."""
    special_tokens = {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2}

    def encode(self, text):
        return [3 + (ord(c) % 200) for c in text]

    def decode(self, ids):
        return "".join(chr((i - 3) % 200 + 32) for i in ids if i >= 3)


def mini_model() -> AIRATransformer:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, seq_len=64, d_model=32, n_layers=1, n_heads=2,
                      n_kv_heads=1, ffn_hidden=64)
    return AIRATransformer(cfg)


def test_collate_masks_padding():
    examples = build_sft_examples(generate_dataset({"R1": 3}, seed=1), FakeTokenizer().encode, 64)
    batch = collate(examples, pad_id=0)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    for row, example in enumerate(examples):
        n = len(example.input_ids)
        assert (batch["labels"][row, n:] == -100).all()
        assert (batch["input_ids"][row, n:] == 0).all()
        assert (batch["attention_mask"][row, n:] == 0).all()


def test_masked_ce_ignores_masked_positions():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 17)
    labels = torch.randint(0, 17, (2, 5))
    labels[0, :3] = -100
    loss = masked_cross_entropy(logits, labels)
    keep = labels != -100
    manual = torch.nn.functional.cross_entropy(logits[keep], labels[keep])
    assert torch.allclose(loss, manual)


def test_sft_fit_reduces_loss(tmp_path):
    model = mini_model()
    examples = build_sft_examples(generate_dataset({"R1": 4}, seed=2), FakeTokenizer().encode, 64)
    cfg = SFTConfig(max_steps=60, batch_size=4, grad_accum=1, lr=3e-3, warmup_steps=2,
                    amp="off", out_dir=str(tmp_path), eval_interval=1000,
                    checkpoint_interval=1000, log_interval=100)
    trainer = SFTTrainer(model, cfg, examples, eval_tasks=(), device=torch.device("cpu"))
    trainer.fit()
    losses = [m["loss"] for m in trainer.metrics]
    assert losses[-1] < losses[0] * 0.6, f"loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_evaluate_reasoning_structure():
    model = mini_model()
    tasks = generate_dataset({"R1": 3}, seed=3)
    report = evaluate_reasoning(model, FakeTokenizer(), tasks, torch.device("cpu"), max_new_tokens=8)
    assert report["tasks"] == 3
    assert 0.0 <= report["overall_accuracy"] <= 1.0
    assert set(report["by_stage"]) == {"R1"}
    assert len(report["results"]) == 3
    json.dumps(report)  # must be serializable


def test_extract_code():
    text = "Here is the function:\n```python\ndef solve(xs):\n    return max(xs)\n```\ndone"
    assert extract_code(text).startswith("def solve")
    assert extract_code("def f(): pass") == "def f(): pass"


def test_generate_answer_excludes_prompt(monkeypatch):
    """Numbers in the question must never be mistaken for the model's answer."""
    import importlib

    from aira.v04.evaluation import reasoning as reasoning_mod
    from aira.v04.tasks import generate_dataset

    def fake_generate(model, idx, max_new_tokens=0, **kwargs):
        # echo the prompt, then emit a fixed continuation
        return torch.cat([idx, torch.tensor([[42, 43]])], dim=1)

    gen_module = importlib.import_module("aira.v03.inference.generate")
    monkeypatch.setattr(gen_module, "generate", fake_generate)
    task = generate_dataset({"R1": 1}, seed=0)[0]
    model = mini_model()
    answer = reasoning_mod.generate_answer(model, FakeTokenizer(), task, torch.device("cpu"))
    assert "999" not in answer  # no prompt content leaks into the answer
    assert answer == FakeTokenizer().decode([42, 43])
