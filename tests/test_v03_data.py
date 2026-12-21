"""v0.3 data engine tests: cleaning, quality, dedupe, splitting, full pipeline."""
import random

from aira.v03.data.cleaning import detect_language, normalize_text, strip_gutenberg_boilerplate
from aira.v03.data.dedupe import exact_duplicates, jaccard, near_duplicates, paragraph_signature
from aira.v03.data.pipeline import DatasetBuildConfig, build_dataset, tokenize_splits
from aira.v03.data.quality import DEFAULT_THRESHOLDS, quality_failures, score_document
from aira.v03.data.sources import SourceSpec
from aira.v03.data.splitting import source_balanced_split

SYLLABLES = ["ka", "lo", "mi", "ne", "ru", "sa", "to", "vi", "ze", "pa", "di",
             "fen", "gor", "hul", "jam", "quel", "wix", "yor", "bra", "shen"]


def make_doc(seed: int, paragraphs: int = 30, words_per_para: int = 90) -> str:
    rng = random.Random(seed)

    def word():
        return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 4)))

    paras = [
        " ".join(word() for _ in range(words_per_para)).capitalize() + "."
        for _ in range(paragraphs)
    ]
    return "\n\n".join(paras) + "\n"


def test_normalize_text():
    raw = "hello\r\nworld\r\n\x00\x07bad\n\n\n\nend"
    out = normalize_text(raw)
    assert "\r" not in out and "\x00" not in out and "\n\n\n" not in out
    assert out.startswith("hello\nworld")


def test_gutenberg_boilerplate():
    raw = "header junk\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nbook text\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nfooter"
    assert strip_gutenberg_boilerplate(raw).strip() == "book text"


def test_quality_scoring():
    good = make_doc(0)
    assert quality_failures(score_document(good), DEFAULT_THRESHOLDS) == []
    reasons = quality_failures(score_document("tiny"), DEFAULT_THRESHOLDS)
    assert any("too short" in r for r in reasons)


def test_dedupe_exact_and_near():
    a = make_doc(1)
    b = make_doc(2)
    near_a = a + "\n\n" + "An extra closing paragraph that only appears in this copy of the text."
    unique, dropped = exact_duplicates([("a", a), ("a_copy", a)])
    assert len(unique) == 1 and dropped[0]["document"] == "a_copy"

    assert jaccard(paragraph_signature(a), paragraph_signature(near_a)) >= 0.8
    unique2, dropped2, scores = near_duplicates([("a", a), ("near_a", near_a), ("b", b)])
    # the keeper is the longest document: near_a survives, a is dropped
    assert {n for n, _ in unique2} == {"near_a", "b"}
    assert dropped2 and dropped2[0]["document"] == "a"
    assert scores


def test_split_is_disjoint_and_balanced():
    docs = [(f"doc{i}", make_doc(i), domain) for i, domain in enumerate(
        ["literature", "literature", "literature", "science", "science", "philosophy"]
    )]
    splits = source_balanced_split(docs, val_frac=0.1, test_frac=0.1)
    names = [n for split in splits.values() for n, _, _ in split]
    assert sorted(names) == sorted(n for n, _, _ in docs)  # nothing lost or duplicated
    assert all(splits[s] for s in ("train", "validation", "test"))
    # held-out splits prefer domain diversity: science must appear in one of them
    heldout_domains = {d for s in ("validation", "test") for _, _, d in splits[s]}
    assert "science" in heldout_domains


def test_pipeline_end_to_end(tmp_path):
    # local sources: no network needed
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    registry, domains = {}, ["literature", "science", "philosophy"]
    for i in range(6):
        path = src_dir / f"source_{i}.txt"
        path.write_text(make_doc(100 + i), encoding="utf-8")
        registry[f"source_{i}"] = SourceSpec(
            f"source_{i}", domains[i % 3], "local", str(path), "public domain (test)"
        )

    cfg = DatasetBuildConfig(
        raw_dir=str(tmp_path / "raw"),
        out_dir=str(tmp_path / "processed"),
        source_names=tuple(registry),
    )
    manifest = build_dataset(cfg, registry=registry)

    assert manifest["version"] == "0.3.0"
    assert len(manifest["provenance"]) == 6
    assert all(p["sha256"] for p in manifest["provenance"])
    assert set(manifest["splits"]) == {"train", "validation", "test"}
    names = [d["document"] for split in manifest["splits"].values() for d in split]
    assert len(names) == len(set(names))  # no document in two splits
    assert manifest["statistics"]["train"]["chars"] > 0

    # token shards record document starts and UTF-8 byte counts
    from aira.v03.tokenizer.bpe import PretokenizedBPE
    tok = PretokenizedBPE.train(make_doc(0), vocab_size=300, special_tokens=["<|eos|>"])
    meta = tokenize_splits(
        {s: tmp_path / "processed" / s for s in ("train", "validation", "test")},
        tok, tmp_path / "tokenized",
    )
    for split, info in meta.items():
        assert info["tokens"] > 0 and info["utf8_bytes"] > 0
        assert info["doc_starts"][0] == 0
        assert info["doc_starts"] == sorted(info["doc_starts"])
