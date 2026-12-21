from aira.tokenizer import BPETokenizer

TEXT = (
    "the quick brown fox jumps over the lazy dog. " * 50
    + "añadir café naïve 日本語 🚀 " * 20
)


def test_train_and_roundtrip():
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    assert tok.vocab_size == 300
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode("utf-8")), "BPE should compress the text"


def test_empty_and_short():
    tok = BPETokenizer.train(TEXT, vocab_size=260)
    assert tok.encode("") == []
    assert tok.decode(tok.encode("a")) == "a"


def test_special_tokens_and_persistence(tmp_path):
    tok = BPETokenizer.train(TEXT, vocab_size=300, special_tokens=["<|endoftext|>"])
    text = "hello <|endoftext|> world"
    ids = tok.encode(text)
    assert tok.special_tokens["<|endoftext|>"] in ids
    assert tok.decode(ids) == text
    tok.save(tmp_path / "tok.json")
    tok2 = BPETokenizer.load(tmp_path / "tok.json")
    assert tok2.vocab_size == tok.vocab_size
    assert tok2.encode(text) == ids
