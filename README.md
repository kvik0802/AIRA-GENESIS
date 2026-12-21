# AIRA Genesis

**Milestone v0.1** - an original language model trained entirely from random
initialization: our own architecture, our own BPE tokenizer, our own data
pipeline, our own pretraining engine, our own evaluation.

The goal of this milestone is not scale. It is to *prove the engine works
correctly*: the model initializes from random weights, learns, validates,
checkpoints, reloads and reproduces.

## Roadmap

```
Foundation -> Knowledge -> Reasoning -> Reinforcement Learning
          -> Autonomous Research -> RSI -> RAGen -> Successor Models
```

AIRA Genesis Core is the **Foundation** stage.

## Architecture (v0.1)

Decoder-only Transformer:

- Pre-norm residual blocks with RMSNorm
- Rotary position embeddings (RoPE)
- Causal multi-head self-attention (fused `scaled_dot_product_attention`)
- SwiGLU feed-forward
- Tied input/output embeddings

`configs/genesis_40m.json` is the 30M-50M milestone configuration:
**41.6M parameters** (512 d_model, 12 layers, 8 heads, 8192 vocab, 512 ctx).
`configs/smoke.json` is a ~2M parameter configuration used to verify the engine.

## Repository layout

```
aira/
  model.py       # 1. decoder-only Transformer
  tokenizer.py   # 2. byte-level BPE trained from scratch
  data.py        # 3. dataset collection, cleaning, packing
  train.py       # 4. pretraining engine (AdamW, warmup+cosine, AMP, checkpoints)
  evaluate.py    # 5. independent evaluation (loss, ppl, bpb, samples)
  v02/           # v0.2: GQA model, pretokenized BPE, DDP training engine, evaluator
  v03/           # v0.3: engineered platform - data, tokenizer, model, training,
                 #       distributed, checkpoint, evaluation, experiment, inference
scripts/
  get_data.py        # fetch a starter corpus
  train_tokenizer.py # train the BPE tokenizer
  prepare_data.py    # clean + split + tokenize to .bin streams
configs/         # smoke and 40M run configurations
tests/           # unit tests for every component
```

## Quickstart

Structured pretraining notebook (Kaggle-ready, 15 sections):
`notebooks/AIRA_Genesis_v0_1_Pretraining.ipynb`

```powershell
python scripts/get_data.py
python scripts/train_tokenizer.py --input data/raw/tinyshakespeare.txt --vocab 1024 --out data/tokenizer.json
python scripts/prepare_data.py --input data/raw/tinyshakespeare.txt --tokenizer data/tokenizer.json --out-dir data/tokens
python -m aira.train --config configs/smoke.json
python -m aira.evaluate --ckpt runs/smoke/best.pt --out runs/smoke/eval_report.json
```

Resume a run:

```powershell
python -m aira.train --config configs/smoke.json --resume runs/smoke/last.pt
```

Tests (this machine has an old pytest-asyncio plugin incompatible with pytest 9,
hence `-p no:asyncio`):

```powershell
python -m pytest tests -q -p no:asyncio
```

## First results (smoke run, RTX 5050 8GB Laptop)

Corpus: TinyShakespeare (1.1 MB), tokenizer vocab 1024 (767 merges),
model 1.97M params, 300 steps, bf16 autocast, ~25k tokens/s.

| metric | start | end |
|---|---|---|
| train loss | 6.98 | 4.13 |
| val loss | 6.19 | 4.45 |
| val perplexity | 488 | 86 |
| bits/byte | - | 2.70 |

Samples went from noise to Shakespeare-flavored text:

```
ROMEO: these is not to ke;
And his lrrother, the mights:
Ons fetter, still not prights are breads with goious ath,
```

## Success criteria

- [x] Model initializes from random weights (no pretrained weights anywhere)
- [x] Training loss decreases (6.98 -> 4.13)
- [x] Validation loss improves (6.19 -> 4.45)
- [x] Checkpoints save and reload correctly (resume continues the same run)
- [x] Training is reproducible (seeded init, seeded batch sampling per step, RNG state in checkpoints)

## Notes on scaling

- 8GB fits the 40M config with batch 8 x grad-accum 8 at 512 context in bf16.
- The 40M config needs an 8192-vocab tokenizer built from a larger corpus;
  retrain the tokenizer and regenerate token streams before launching it.
- Cloud GPUs are the path for 100M-300M experiments; the engine is unchanged,
  only `configs/` changes.
