import numpy as np
import torch

from aira.data import TokenDataset, clean_text, split_train_val


def test_clean_text():
    raw = "hello\r\nworld\r\n\x00\x07bad\n\n\n\nend"
    out = clean_text(raw)
    assert "\r" not in out
    assert "\x00" not in out
    assert "\n\n\n" not in out
    assert "hello\nworld" in out


def test_clean_text_drops_huge_lines():
    raw = "ok\n" + "x" * 50 + "\nok"
    out = clean_text(raw, max_line_len=10)
    assert "x" * 50 not in out


def test_split_train_val():
    text = "a" * 100 + "\n" + "b" * 100 + "\n"
    train, val = split_train_val(text, 0.5)
    assert train.endswith("\n")
    assert train + val == text
    assert len(val) > 0


def test_token_dataset(tmp_path):
    p = tmp_path / "x.bin"
    np.arange(100, dtype=np.uint16).tofile(p)
    ds = TokenDataset(p, seq_len=16)
    assert len(ds) == (100 - 1) // 16
    x, y = ds[0]
    assert x.shape == (16,) and y.shape == (16,)
    assert torch.equal(y[:-1], x[1:])
    assert int(x[0]) == 0 and int(y[-1]) == 16
