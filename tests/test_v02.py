import random

import torch

from aira.v03.model import AIRATransformer as AIRATransformerV2
from aira.v03.model import MODEL_PRESETS, ModelConfig as ModelConfigV2
from aira.v02.train import lr_at, steps_for_budget, tokens_per_step, TrainConfigV2
from aira.v02.tokenizer import PretokenizedBPE


def mini_cfg(**kw) -> ModelConfigV2:
    base = dict(vocab_size=128, seq_len=32, d_model=64, n_layers=2, n_heads=4,
                n_kv_heads=2, ffn_hidden=128, qk_norm=True)
    base.update(kw)
    return ModelConfigV2(**base)


def test_preset_param_counts():
    small = AIRATransformerV2(MODEL_PRESETS["small"]).num_params()
    base = AIRATransformerV2(MODEL_PRESETS["base"]).num_params()
    assert 15_000_000 <= small <= 25_000_000, small
    assert 35_000_000 <= base <= 50_000_000, base


def test_forward_shapes_and_gqa():
    cfg = mini_cfg()
    model = AIRATransformerV2(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(loss)
    # GQA: K/V have fewer heads than Q
    attn = model.blocks[0].attn
    k = attn.k_proj(torch.randn(2, 16, cfg.d_model))
    assert k.shape[-1] == cfg.n_kv_heads * attn.head_dim
    assert cfg.n_kv_heads < cfg.n_heads


def test_causality():
    torch.manual_seed(0)
    cfg = mini_cfg()
    model = AIRATransformerV2(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    x2 = x.clone()
    x2[:, 8:] = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    assert torch.allclose(l1[:, :8], l2[:, :8], atol=1e-5)


def test_gradients_flow_and_are_finite():
    torch.manual_seed(0)
    cfg = mini_cfg()
    model = AIRATransformerV2(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)


def test_finite_difference_gradcheck():
    torch.manual_seed(0)
    cfg = mini_cfg(vocab_size=32, seq_len=16, d_model=32, n_heads=2, n_kv_heads=1, ffn_hidden=64)
    model = AIRATransformerV2(cfg).double()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    y = torch.randint(0, cfg.vocab_size, (1, 8))
    _, loss = model(x, y)
    loss.backward()

    worst = 0.0
    eps = 1e-6
    params = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    rng = random.Random(0)
    for _ in range(3):
        name, p = params[rng.randrange(len(params))]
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
        rel = abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic))
        worst = max(worst, rel)
        print(f"gradcheck {name}: rel err {rel:.2e}")
    assert worst < 1e-3


def test_tokenizer_roundtrip():
    text = ("It was the best of times, it was the worst of times. " * 30
            + "café naïve 日本語 🚀 " * 5)
    tok = PretokenizedBPE.train(text, vocab_size=320, special_tokens=["<|eos|>"])
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert len(ids) < len(text.encode("utf-8"))
    assert tok.decode(tok.encode("café 日本語 <|eos|> x")) == "café 日本語 <|eos|> x"


def test_token_budget_math():
    cfg = TrainConfigV2(token_budget=1_000_000, batch_size=8, grad_accum=2)
    tps = tokens_per_step(cfg, world_size=1, seq_len=256)
    assert tps == 8 * 2 * 256
    assert steps_for_budget(cfg, 1, 256) == 1_000_000 // tps
    # two GPUs consume the budget in half the steps
    assert steps_for_budget(cfg, 2, 256) == 1_000_000 // (tps * 2)


def test_checkpoint_roundtrip(tmp_path):
    from aira.v02.train import build_optimizer, load_checkpoint, save_checkpoint

    torch.manual_seed(0)
    cfg = mini_cfg()
    model = AIRATransformerV2(cfg)
    tcfg = TrainConfigV2(token_budget=1000)
    opt = build_optimizer(model, tcfg)
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        logits_before, _ = model(x)

    path = tmp_path / "ckpt.pt"
    save_checkpoint(model, opt, None, 3, 1.5, cfg, tcfg, path)

    model2 = AIRATransformerV2(cfg)
    opt2 = build_optimizer(model2, tcfg)
    ckpt = load_checkpoint(path, model2, opt2, None, torch.device("cpu"))
    assert ckpt["step"] == 3
    with torch.no_grad():
        logits_after, _ = model2(x)
    assert torch.equal(logits_before, logits_after)


def test_doc_balanced_sampling(tmp_path):
    import json

    import numpy as np

    from aira.v02.train import TokenStreams

    rng = np.random.default_rng(0)
    for split, n in {"train": 400, "validation": 200, "test": 200}.items():
        rng.integers(0, 100, n, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    doc_starts = [0, 150, 300]
    (tmp_path / "meta_v02.json").write_text(
        json.dumps({"token_files": {"train": {"path": "train.bin", "doc_starts": doc_starts}}}),
        encoding="utf-8",
    )

    streams = TokenStreams(tmp_path, doc_balanced=True)
    assert streams.doc_starts["train"] == doc_starts

    x, y = streams.batch("train", 0, 0, 8, 16, 1337)
    assert x.shape == (8, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])
    x2, _ = streams.batch("train", 0, 0, 8, 16, 1337)
    assert torch.equal(x, x2)  # deterministic per step/rank


def test_lr_schedule_continuous_and_bounded():
    cfg = TrainConfigV2(lr=3e-4, min_lr=3e-5, warmup_steps=10)
    total = 100
    lrs = [lr_at(s, total, cfg) for s in range(total)]
    assert lrs[0] < lrs[9]  # warmup rises
    assert abs(lrs[10] - cfg.lr) < 1e-6  # peaks right after warmup
    assert lrs[-1] >= cfg.min_lr - 1e-9  # never below min
    assert all(b <= a + 1e-9 for a, b in zip(lrs[10:], lrs[11:]))  # monotone decay
