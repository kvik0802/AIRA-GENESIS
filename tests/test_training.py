import torch

from aira.v03.model import AIRATransformer as GenesisModel
from aira.v03.model import ModelConfig


def tiny_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=64, seq_len=32, d_model=64, n_layers=2, n_heads=4, ffn_hidden=128)


def test_loss_decreases():
    """The engine must actually learn: overfit a periodic sequence."""
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = GenesisModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    seq = torch.arange(cfg.vocab_size).repeat(3)
    x = seq[:-1].unsqueeze(0).repeat(8, 1)[:, : cfg.seq_len]
    y = seq[1:].unsqueeze(0).repeat(8, 1)[:, : cfg.seq_len]

    losses = []
    for _ in range(40):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    assert last < first * 0.7, f"loss did not decrease: {first:.3f} -> {last:.3f}"


def test_checkpoint_reload_is_exact(tmp_path):
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = GenesisModel(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        logits, _ = model(x)

    path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict()}, path)

    model2 = GenesisModel(cfg).eval()
    ckpt = torch.load(path, weights_only=False)
    model2.load_state_dict(ckpt["model"])
    with torch.no_grad():
        logits2, _ = model2(x)
    assert torch.allclose(logits, logits2)


def test_init_is_random():
    """Two constructions must produce different weights (no constant init)."""
    torch.manual_seed(0)
    a = GenesisModel(tiny_cfg())
    torch.manual_seed(1)
    b = GenesisModel(tiny_cfg())
    assert not torch.equal(a.token_embedding.weight, b.token_embedding.weight)
