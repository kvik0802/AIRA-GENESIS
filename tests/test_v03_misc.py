"""v0.3 inference and experiment tracking tests."""
import torch

from aira.v03.experiment.tracking import ExperimentTracker
from aira.v03.inference.generate import generate
from aira.v03.model.transformer import AIRATransformer, ModelConfig


def mini_model() -> AIRATransformer:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, seq_len=32, d_model=32, n_layers=1, n_heads=2,
                      n_kv_heads=1, ffn_hidden=64)
    return AIRATransformer(cfg)


def test_generate_strategies():
    model = mini_model()
    x = torch.randint(0, model.cfg.vocab_size, (1, 4))
    for strategy in ("greedy", "temperature", "top_k", "top_p"):
        out = generate(model, x, max_new_tokens=5, strategy=strategy)
        assert out.shape == (1, 9)
        assert out[:, :4].tolist() == x.tolist()  # prompt preserved


def test_generate_eos_stops():
    model = mini_model()
    x = torch.randint(0, model.cfg.vocab_size, (1, 4))
    first = int(generate(model, x, max_new_tokens=1, strategy="greedy")[0, -1])
    out = generate(model, x, max_new_tokens=5, strategy="greedy", eos_id=first)
    assert out.shape[1] == 5  # prompt + the single EOS token


def test_experiment_tracker(tmp_path):
    tracker = ExperimentTracker(tmp_path, "test-exp", {"lr": 3e-4, "steps": 10})
    tracker.record("metrics", {"loss": 1.0})
    summary = tracker.summary()
    assert summary["experiment_id"].startswith("test-exp-")
    assert set(summary["artifacts"]) == {"config.json", "metrics.json"}
    assert ExperimentTracker.load_config(tracker.dir)["lr"] == 3e-4
