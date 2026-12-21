"""v0.3 training, checkpoint and evaluation tests - including the two things the
v0.2 review demanded: exact token accounting and resume == uninterrupted."""
import math

import numpy as np
import torch

from aira.v03.checkpoint.checkpoint import load_checkpoint, save_checkpoint
from aira.v03.evaluation.metrics import bits_per_byte, bits_per_token, perplexity
from aira.v03.model.transformer import AIRATransformer, ModelConfig
from aira.v03.training.config import TrainConfig
from aira.v03.training.engine import TokenStreams, Trainer
from aira.v03.training.scheduler import lr_at


def mini_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=64, seq_len=16, d_model=32, n_layers=1, n_heads=2,
                       n_kv_heads=1, ffn_hidden=64)


def make_streams(tmp_path):
    rng = np.random.default_rng(0)
    for split, n in {"train": 2000, "validation": 400, "test": 400}.items():
        rng.integers(0, 64, n, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    return TokenStreams(tmp_path, doc_balanced=False)


def make_cfg(**kw) -> TrainConfig:
    base = dict(batch_size=4, grad_accum=1, token_budget=4 * 4 * 16,  # 4 steps of 64 tokens
                warmup_steps=1, eval_interval=2, eval_batches=2, checkpoint_interval=10,
                log_interval=1, early_stop_patience=0, amp="off")
    base.update(kw)
    return TrainConfig(**base)


def test_token_accounting_reports_actuals(tmp_path):
    cfg = make_cfg()
    trainer = Trainer(AIRATransformer(mini_cfg()), mini_cfg(), cfg, make_streams(tmp_path),
                      device=torch.device("cpu"))
    report = trainer.fit()
    tps = cfg.tokens_per_step(1, 16)
    assert report["planned_steps"] == 4
    assert report["completed_steps"] == 4
    assert report["tokens_planned"] == 4 * tps
    assert report["tokens_processed"] == 4 * tps  # actual == planned only when fully consumed
    assert report["stop_reason"] == "completed"


def test_early_stop_reports_honestly(tmp_path):
    cfg = make_cfg(token_budget=100 * 4 * 16, eval_interval=2, early_stop_patience=1)
    trainer = Trainer(AIRATransformer(mini_cfg()), mini_cfg(), cfg, make_streams(tmp_path),
                      device=torch.device("cpu"))
    # force a validation plateau: 5.0 (best), then 6.0 (no improvement) -> stop
    values = iter([5.0, 6.0, 6.0, 6.0])
    trainer.evaluate = lambda: next(values, 6.0)
    report = trainer.fit()
    tps = cfg.tokens_per_step(1, 16)
    assert report["stop_reason"] == "early_stop"
    assert report["completed_steps"] == 4  # stopped at the 2nd eval, not the planned 100
    assert report["tokens_processed"] == 4 * tps
    assert report["tokens_processed"] < report["tokens_planned"]  # never claims the budget
    assert report["consumed_fraction"] < 0.1


def test_accounting_uses_global_tokens_with_ddp(tmp_path):
    """The planned budget must use the same GLOBAL token definition as the
    processed count - the v0.3 review caught consumed_fraction == 2.0 here."""
    cfg = make_cfg()
    trainer = Trainer(AIRATransformer(mini_cfg()), mini_cfg(), cfg, make_streams(tmp_path),
                      device=torch.device("cpu"), world_size=2)
    report = trainer.fit()
    global_tps = cfg.tokens_per_step(2, 16)
    assert report["world_size"] == 2
    assert report["global_tokens_per_step"] == global_tps
    assert report["tokens_per_gpu_per_step"] == cfg.tokens_per_step(1, 16)
    assert report["planned_steps"] == cfg.token_budget // global_tps
    assert report["tokens_planned"] == report["planned_steps"] * global_tps
    assert abs(report["consumed_fraction"] - 1.0) < 1e-9


def test_data_version_mismatch_is_rejected(tmp_path):
    from aira.v03.evaluation.evaluate import verify_data_version
    from aira.v03.utils.io import sha256_file

    meta = tmp_path / "meta.json"
    meta.write_text('{"train": {}}', encoding="utf-8")
    assert verify_data_version({"extra": {"data_meta_sha256": sha256_file(meta)}}, meta)

    try:
        verify_data_version({"extra": {"data_meta_sha256": "0" * 64}}, meta)
    except ValueError as exc:
        assert "dataset version mismatch" in str(exc)
    else:
        raise AssertionError("a version mismatch must raise")


def test_resume_matches_uninterrupted(tmp_path):
    streams = make_streams(tmp_path)
    cfg = make_cfg()

    # uninterrupted run
    torch.manual_seed(0)
    a = Trainer(AIRATransformer(mini_cfg()), mini_cfg(), cfg, streams, device=torch.device("cpu"))
    losses_a = [a.train_step(s)["loss"] for s in range(4)]

    # 2 steps, checkpoint, fresh engine, resume, 2 more steps
    torch.manual_seed(0)  # same init as a
    b = Trainer(AIRATransformer(mini_cfg()), mini_cfg(), cfg, streams, device=torch.device("cpu"))
    [b.train_step(s) for s in range(2)]
    ckpt_path = save_checkpoint(
        tmp_path / "ckpt.pt", model=b.model, optimizer=b.opt, scaler=b.scaler,
        step=2, completed_steps=2, tokens_processed=2 * cfg.tokens_per_step(1, 16),
        best_val_loss=1.0, model_config=mini_cfg(), train_config=cfg, sampler_position=2,
    )
    c = Trainer(AIRATransformer(mini_cfg()), mini_cfg(), cfg, streams, device=torch.device("cpu"))
    ckpt = load_checkpoint(ckpt_path, c.model, c.opt, c.scaler, torch.device("cpu"))
    assert ckpt["completed_steps"] == 2 and ckpt["tokens_processed"] == 2 * cfg.tokens_per_step(1, 16)
    losses_c = [c.train_step(s)["loss"] for s in range(2, 4)]

    for resumed, original in zip(losses_c, losses_a[2:]):
        assert abs(resumed - original) < 1e-5, (resumed, original)


def test_checkpoint_roundtrip_identical_logits(tmp_path):
    cfg = mini_cfg()
    torch.manual_seed(0)
    model = AIRATransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        before, _ = model(x)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save_checkpoint(tmp_path / "rt.pt", model=model, optimizer=opt, step=1,
                           model_config=cfg, train_config=TrainConfig())
    model2 = AIRATransformer(cfg)
    load_checkpoint(path, model2)
    with torch.no_grad():
        after, _ = model2(x)
    assert torch.equal(before, after)
    # atomic write: no temp file left behind
    assert not list(tmp_path.glob("*.tmp"))


def test_bits_per_byte_uses_utf8_bytes():
    text = "日本語のテキストは文字より多くのバイトを使う"  # chars != bytes
    n_chars, n_bytes = len(text), len(text.encode("utf-8"))
    assert n_bytes > n_chars
    loss, tokens = 3.0, 100
    bpb = bits_per_byte(loss, tokens, n_bytes)
    assert math.isclose(bpb, loss * tokens / math.log(2) / n_bytes)
    # using char counts (fewer) would give a LARGER, wrong value
    assert bpb < bits_per_byte(loss, tokens, n_chars)
    assert math.isclose(bits_per_token(loss), loss / math.log(2))
    assert math.isclose(perplexity(loss), math.exp(loss))


def test_lr_schedule_resumes_continuously():
    cfg = TrainConfig(lr=3e-4, min_lr=3e-5, warmup_steps=10)
    total = 100
    lrs = [lr_at(s, total, cfg) for s in range(total)]
    assert lrs[0] < lrs[9]
    assert abs(lrs[10] - cfg.lr) < 1e-6
    assert all(b <= a + 1e-9 for a, b in zip(lrs[10:], lrs[11:]))
