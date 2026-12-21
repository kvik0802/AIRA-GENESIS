"""v0.3 model and tokenizer tests."""
import random

import torch

from aira.v03.model.transformer import AIRATransformer, MODEL_PRESETS, ModelConfig
from aira.v03.tokenizer.benchmark import benchmark_tokenizer, summarize
from aira.v03.tokenizer.bpe import PretokenizedBPE


def mini_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=128, seq_len=32, d_model=64, n_layers=2, n_heads=4,
                n_kv_heads=2, ffn_hidden=128)
    base.update(kw)
    return ModelConfig(**base)


def test_preset_param_counts():
    expected = {"small": (15e6, 25e6), "base": (35e6, 50e6), "large": (90e6, 130e6)}
    for name, (lo, hi) in expected.items():
        n = AIRATransformer(MODEL_PRESETS[name]).num_params()
        assert lo <= n <= hi, f"{name}: {n:,} params outside [{lo:.0f}, {hi:.0f}]"


def test_forward_causality_and_gradients():
    torch.manual_seed(0)
    cfg = mini_cfg()
    model = AIRATransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(loss)

    model.eval()
    x2 = x.clone()
    x2[:, 8:] = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    assert torch.allclose(l1[:, :8], l2[:, :8], atol=1e-5)

    model.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_finite_difference_gradcheck():
    torch.manual_seed(0)
    cfg = mini_cfg(vocab_size=32, seq_len=16, d_model=32, n_heads=2, n_kv_heads=1, ffn_hidden=64)
    model = AIRATransformer(cfg).double()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    y = torch.randint(0, cfg.vocab_size, (1, 8))
    _, loss = model(x, y)
    loss.backward()

    eps, worst = 1e-6, 0.0
    params = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    rng = random.Random(0)
    for _ in range(3):
        _, p = params[rng.randrange(len(params))]
        idx = tuple(rng.randrange(s) for s in p.shape)
        orig = p[idx].item()
        with torch.no_grad():
            p[idx] = orig + eps
            _, lp = model(x, y)
            p[idx] = orig - eps
            _, lm = model(x, y)
            p[idx] = orig
        numeric = (lp.item() - lm.item()) / (2 * eps)
        analytic = p.grad[idx].item()
        worst = max(worst, abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic)))
    assert worst < 1e-3, worst


def test_tokenizer_benchmark_harness():
    text = ("It was the best of times, it was the worst of times. " * 30
            + "café naïve 日本語 🚀 " * 5)
    result = benchmark_tokenizer(text, vocab_size=320, special_tokens=["<|eos|>"])
    assert result["roundtrip_ok"]
    assert result["bytes_per_token"] > 1
    # a repetitive corpus can run out of mergeable pairs before reaching the request;
    # the harness must report that honestly instead of pretending the target was met
    assert 256 < result["vocab_size"] <= 320
    assert result["reached_target"] == (result["vocab_size"] == 320)
    table = summarize([result])
    assert str(result["vocab_size"]) in table
