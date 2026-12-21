import torch

from aira.v03.inference.generate import generate
from aira.v03.model import AIRATransformer as GenesisModel
from aira.v03.model import ModelConfig


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=64, seq_len=32, d_model=64, n_layers=2, n_heads=4, ffn_hidden=128)
    base.update(kw)
    return ModelConfig(**base)


def test_param_count_genesis_40m():
    cfg = ModelConfig(
        vocab_size=8192, seq_len=512, d_model=512, n_layers=12, n_heads=8, ffn_hidden=1344
    )
    n = GenesisModel(cfg).num_params()
    assert 30_000_000 <= n <= 50_000_000, f"{n:,} params outside milestone range"


def test_forward_shapes():
    cfg = tiny_cfg()
    model = GenesisModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss.item() > 0
    _, none_loss = model(x)
    assert none_loss is None


def test_causality():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = GenesisModel(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    x2 = x.clone()
    x2[:, 8:] = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    assert torch.allclose(l1[:, :8], l2[:, :8], atol=1e-5)


def test_generate():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = GenesisModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 4))
    out = generate(model, x, max_new_tokens=8, strategy="top_k", top_k=10)
    assert out.shape == (1, 12)
    assert out[:, :4].tolist() == x.tolist()
