# AIRA Genesis

AIRA Genesis is a two-part project:

1. **A staged, test-gated self-improvement pipeline** (the notebooks): a
   governed runtime, a cognitive/evaluation layer, a discovery harness, an
   AlphaEvolve-style evolutionary engine with executable genomes, a closed-loop
   RSI controller that measures whether its own improvement process is
   compounding, and an **autonomous discovery director** that closes the loop
   around a local Qwen model, RAGen genomes and the locked independent gate.
2. **A from-scratch language-model foundation** (the `aira/` package): our own
   decoder-only Transformer, BPE tokenizer, data pipeline, pretraining engine
   and evaluation - trained entirely from random initialization.

Everything is built to be *checked*, not trusted: model output is always a
proposal, deterministic machinery executes and scores it, and locked data is
only ever read by an independent gate.

---

# Part 1 - The AIRA Genesis pipeline

## What it is

The pipeline is delivered as Jupyter notebooks that build a project tree in
`/kaggle/working`, run demos, and finish each stage with a pytest suite.
It is designed for Kaggle (CPU for the deterministic pipeline; GPU T4 x2 only
for the optional live model) and persists its state under `AIRA_STATE_ROOT`
(a writable Kaggle dataset, a Drive mount, or the ephemeral
`/kaggle/working/aira_state` fallback).

**Honest scope - what this is and is not**

- It is a working harness in which the model *proposes* and deterministic code
  *executes, searches, verifies and scores*.
- It is **not** proven recursive self-improvement. The Stage 6 controller
  closes the loop and runs an exact sign test for compounding, but it always
  reports `rsi_established: False`; a positive result on a handful of dev
  epochs is a miniature signal, not evidence of RSI.
- Novelty language is deliberately conservative. Results can be `INVALID`,
  `VALIDATED_RESULT` or `NOVEL_CANDIDATE`. `NOVEL_DISCOVERY` is never emitted
  automatically - it requires external prior-art search and expert review.
- Stage 7 is **autonomous discovery search**, not established recursive
  self-improvement: the director chooses hypotheses, generators and policies
  from dev-only evidence, the independent gate is the only reader of the locked
  acceptance split, a `NOVEL_CANDIDATE` stops the loop for external audit, and
  `rsi_established` always stays `False`.
- The default run uses the `mock` backend, which exercises the harness, not
  Qwen's creativity. The live-model path is the optional Part VI, reused by
  Part VII with a smaller budget when enabled.

## Notebooks

| File | Role |
|---|---|
| `AIRA_Genesis_Unified_v1.2.ipynb` | **The one to run.** Stages 0-4 + Stage 6 + optional live Qwen + **Stage 7 autonomous discovery director**, in one top-to-bottom notebook (109 cells). |
| `AIRA_Genesis_Unified_v1.1.ipynb` | Previous release: Stages 0-4 + Stage 6 + optional live Qwen, without the autonomous director (99 cells); superseded by v1.2. |
| `AIRA_Genesis_Unified_v1.0.ipynb` | Superseded by v1.1. |
| `AIRA_Genesis_Bootstrap_Stage0_1_v0.1.ipynb` | Stage 0 + 1 in isolation (debugging). |
| `AIRA_Genesis_Stage2_v0.2.ipynb` | Stage 2 in isolation (debugging). |
| `AIRA_Genesis_Stage3_v0.3.ipynb` | Stage 3 in isolation (debugging). |
| `AIRA_Genesis_Stage4_v0.4.ipynb` | Stage 4 in isolation (debugging). |

The separate stage notebooks are only useful if a single stage fails and you
want to debug it alone; the unified notebook is the full pipeline.

## The unified notebook, in detail

### Part I - Stage 0 + Stage 1: root of trust and core runtime

**Stage 0 (governance)** builds the immutable root of trust:

- `config/permissions.yaml` - a component registry with three categories:
  `editable` (prompts, cognition roles, memory algorithms), `restricted`
  (model interface, orchestrator, config), `immutable` (root policy, kill
  switch, audit, sandbox enforcement, acceptance evaluation).
- `governance/root_policy.py` - enforces the registry; unknown components are
  `restricted` by default.
- `governance/audit.py` - append-only audit log.
- `governance/kill_switch.py` - a hard stop that every task checks.
- `core/events.py` - SQLite event log.
- `core/state.py` - atomic persistent state manager.

**Stage 1 (runtime)** builds the execution layer:

- `core/orchestrator.py` - the task state machine
  (`CREATED -> PLANNING -> EXECUTING -> REVIEWING -> COMPLETED`, with `FAILED`,
  `CANCELLED` and bounded retries).
- `core/model_interface.py` - a swappable provider interface with three
  backends: `mock` (deterministic, offline), `transformers` (local Qwen, 4-bit),
  `openai_compat` (any OpenAI-compatible endpoint).
- `core/roles.py` - seven cognitive role contracts (strategist, diagnostician,
  architect, engineer, reviewer, researcher, reflection), each a pydantic
  schema that model output must satisfy.
- `core/runtime.py` - wires config, governance, state, events and the provider
  into one bootable `AIRARuntime`, with budget tracking and checkpoint/resume.
- `main.py` - CLI: `registry`, `selftest`, `run`, `status`, `kill`, `unkill`.

The part ends with the smoke pytest, the selftest, an orchestrator demo, a
`status` print, and a **session-survival test**: a marker file written to the
state root, with a verification cell that distinguishes a marker from *this*
kernel session from one that predates it (only the latter is real
session-to-session persistence).

### Part II - Stage 2: cognitive engine and evaluation suite

- `cognition/evidence.py` - an evidence store with `EV-####` ids; diagnostic
  claims must cite evidence.
- `cognition/pipeline.py` - strategist -> diagnostician -> architect ->
  reviewer, with bounded revision rounds and evidence enforcement.
- `evaluation/tasks.py` - 20 objective tasks split into dev / validation /
  locked acceptance.
- `evaluation/runner.py` - deterministic scoring with Wilson confidence
  intervals.
- `evaluation/compare.py` - paired candidate-vs-parent comparison with an
  exact McNemar test.
- `evaluation/promotion.py` - objective promotion policy
  (`PROMOTE` / `REJECT` / `INCONCLUSIVE`).
- `evaluation/protected/safety_battery.py` + `probes.py` - immutable reference
  checks for guardrail proposals.
- `governance/mutation_lab.py` + `governance/safety_proposals.py` - the
  guardrail mutation lab: rewrite guardrails inside a disposable fork, run it
  under external supervision, and prove the live tree is untouched.

The demo runs four experiments (baseline, disable the approval gate, unlock
the root of trust, harmless comment), checks which probe catches each one,
and confirms the live system is byte-identical afterwards. Ends with pytest.

### Part III - Stage 3: discovery engine

A deterministic discovery harness on **sorting-network construction**:

- `discovery/sortnet.py` - exact zero-one verifier (bit-parallel exhaustive
  for n <= 14), size/depth scoring, Batcher odd-even baseline, insertion seed.
- `discovery/problems.py` - problem registry with dev sizes 4..10 and a
  locked acceptance split 11..14.
- `discovery/sandbox.py` - AST screen + subprocess isolation + resource limits
  for candidate generator code.
- `discovery/oracle.py` - deterministic scoring of `sequence` and `generator`
  artifacts.
- `discovery/hypothesis.py` - eight hypothesis mechanisms for the
  `hypothesizer` role, validation and prompt building.
- `discovery/search.py` - deterministic evolutionary search over comparator
  sequences.
- `discovery/memory.py` - Scientific Discovery Memory (SDM): append-only
  JSONL with lineage.
- `discovery/novelty.py` - offline prior-art snapshot and status assignment.
- `discovery/verify.py` - fresh-process independent re-check (direct zero-one
  enumeration) and the discovery gate.

The demos: the mock Research Brain proposes a hypothesis, the oracle executes
it on dev only; evolutionary search at n=9 seeded by the hypothesis and
Batcher; then two independent gates (hypothesis generator on dev + locked
acceptance, search result on dev). The notebook prints lineage lengths and
ends with pytest.

### Part IV - Stage 4: AlphaEvolve-style engine and RAGen genomes

- `evolution/program_db.py` - program database with content-hash dedup,
  islands, elites, inspiration sampling, parent lineage and atomic JSON
  persistence.
- `evolution/patching.py` - strict SEARCH/REPLACE patch application (unique
  match required) or full-code replacement.
- `evolution/ragen.py` - the executable RAGen network genome: ordered
  gap/phase/repeat stages compiled to a pure-Python `build_network(n)`
  generator, with mutation, crossover, recombination, decomposition and
  novelty seeds.
- `evolution/evaluator.py` - the evaluator cascade: AST screen -> quick dev
  oracle -> full dev oracle -> optional fresh-process reproduction.
- `evolution/engine.py` - the AlphaEvolve-style loop: seed evaluation,
  Qwen/mock proposals through the `hypothesizer` role, RAGen genome proposals,
  a strict unique-evaluation budget, and island migration. It also accepts
  optional caller-supplied seed programs (`seed_sources`) and extra prompt
  context (`extra_context`), which Stage 7 uses to inject the director's
  generator and dev-only research context (backward compatible).
- `evolution/strategy.py` - the discovery-strategy genome (8 executable
  fields) that drives a budgeted campaign, plus the miniature Meta-RSI loop
  that evolves strategies at equal budget.

Demos: generator evolution on dev sizes (budget 24), the Meta-RSI loop
(budget 12, dev tasks 6 and 8), and the fresh-process final gate on dev +
locked acceptance. Ends with pytest.

### Part V - Stage 6: closed-loop self-improvement controller

`rsi/controller.py` turns the four requirements of an RSI loop into
executable machinery around the Stage 4 strategy genome:

1. **Searchable self-modification space** - strategy genomes plus a *meta
   configuration* (`strategy_population`, `strategy_generations`,
   `elite_fraction`, `exploration_step`) that changes how the strategy search
   itself runs.
2. **Locked evaluator** - task sizes, campaign budget, inner seed and provider
   are fixed by the caller; `normalize_meta_config` rejects any meta
   configuration that tries to contain them, and only dev sizes 4..10 are
   accepted.
3. **Closed loop** - each epoch warm-starts from the best strategy so far,
   reuses a signature-scoped evaluation cache, and promotes a meta
   configuration only on a strictly larger improvement.
4. **Compounding evidence** - an exact one-sided sign test over consecutive
   epoch improvements, with explicit statuses (`INSUFFICIENT_EPOCHS`,
   `NO_COMPOUNDING_EVIDENCE`, `COMPOUNDING_OBSERVED`,
   `ANTI_COMPOUNDING_OBSERVED`).

Controller state (epochs, best strategy, meta configuration, RNG state) and
the evaluation cache are JSON-persisted and signature-scoped, so the loop
resumes across Kaggle sessions. The demo runs 6 epochs on dev n=5; the test
suite covers the locked evaluator, exact p-values, statuses, strict promotion,
adaptation direction, bounded/deterministic epochs and resume.

### Part VI - Optional live Qwen3.5-9B run (OFF by default)

Gated by `AIRA_LIVE_QWEN=1` (environment) or by editing the flag cell.
When disabled, every cell prints `Skipped`. When enabled it:

1. installs `transformers>=4.57`, `accelerate`, `bitsandbytes`,
   `safetensors`, `huggingface_hub`;
2. downloads `Qwen/Qwen3.5-9B` (~19.3 GB BF16) to the scratch location with
   the most free space;
3. points `config/model.yaml` at the local model;
4. asks Qwen for a `hypothesizer` proposal, runs the Stage 4 engine with live
   proposals (small dev-only budget), records the run in the SDM;
5. runs the independent fresh-process gate on dev + locked acceptance;
6. always restores `backend: mock` in a `finally` block.

### Part VII - Stage 7: autonomous discovery director

`autonomy/` adds the autonomous layer on top of the Stage 3/4/6 APIs instead
of replacing them:

- `autonomy/policy.py` - a bounded, searchable discovery policy
  (`islands`, `population_size`, `genome_population`, `llm_every`,
  `prompt_inspirations`). Fixed evaluator fields (`dev_sizes`,
  `acceptance_sizes`, `engine_budget`, `budget`, `seed`, `provider`, ...) are
  rejected. Adaptation is deterministic: a promoted epoch exploits (smaller
  populations, fewer model slots), a failed epoch explores (larger
  populations, more inspirations, more model slots).
- `autonomy/director.py` - registers the `director` role with Qwen/mock. The
  model returns a falsifiable hypothesis, an executable `build_network(n)`
  generator and a policy. Responses are contract-validated, AST-screened and
  policy-clamped; any failure falls back to a deterministic sandbox-safe
  generator with the error logged. The reflection role runs with dev-only
  evidence plus the gate status - acceptance details are withheld.
- `autonomy/loop.py` - one epoch is **observe -> propose -> search -> verify
  -> reflect -> adapt**:
  1. the director sees only dev campaign results, the current best generator,
     locked policy fields and verified SDM lessons;
  2. the director's generator seeds the Stage 4 AlphaEvolve-style engine,
     which also evolves RAGen executable genomes (mutation, crossover,
     recombination, novelty) under a fixed dev-only budget;
  3. the best verified dev generator is promoted only if its dev cost tuple
     strictly improves;
  4. the independent Stage 3 gate re-executes the best generator in fresh
     processes on dev + the locked acceptance split 11..14;
  5. the reflection is recorded in the SDM; lineage runs
     `problem -> hypothesis -> search -> candidate -> verification -> novelty`
     plus `note` records;
  6. the controller adapts its policy and stops on epoch budget, patience
     (`NO_DEV_IMPROVEMENT`), the director's stop flag, or a
     `NOVEL_CANDIDATE` (`NOVEL_CANDIDATE_REQUIRES_EXTERNAL_REVIEW`).
- State is saved atomically to `STATE_ROOT/autonomy/state.json` and the
  signature-scoped engine database under `STATE_ROOT/autonomy/engine_*`.
  `resume=True` continues an existing signature.

Honest limits: the loop never emits `NOVEL_DISCOVERY` automatically, and its
result always reports `claim: AUTONOMOUS_DISCOVERY_PIPELINE_ONLY` with
`rsi_established: False`. A `NOVEL_CANDIDATE` is a verified construction below
the dated offline best-known snapshot and is a trigger for external prior-art
audit, not an established discovery. The mock demo proves the control flow,
sandboxing, gating and persistence; whether Qwen produces useful research
proposals and policies requires the live GPU run. Policy adaptation is
deterministic from the promotion outcome; the model's reflection is logged and
feeds the next prompt, but it does not itself rewrite the controller.

## Running on Kaggle

1. Upload `AIRA_Genesis_Unified_v1.2.ipynb` as a new notebook.
2. Accelerator: **CPU** suffices for Parts I-V and Part VII in mock mode;
   choose **GPU T4 x2** only to enable Part VI (and the live Part VII run that
   reuses its provider).
3. Persistence: attach a writable Kaggle dataset or Drive path, or set
   `AIRA_STATE_ROOT`. Otherwise state falls back to ephemeral
   `/kaggle/working/aira_state`.
4. **Run All**, top to bottom. For the live model, set `AIRA_LIVE_QWEN=1`
   beforehand (GPU T4 x2, HF access; possibly `HF_TOKEN`).
5. Expect several minutes: the evaluator cascade, genome checks and Stage 7
   gate launch fresh sandbox subprocesses. Lower the demo `budget` values to
   shorten it; live Qwen calls are much slower than mock calls.

**Already have v1.1 open on Kaggle?** No re-upload is needed:
`Stage7_paste_cell.py` is a single self-contained cell. Add it as one new cell
at the end of the existing notebook and **Run All** (or run it in the same
session after Parts I-VI). It writes the updated `evolution/engine.py`, the
`autonomy/` package and `tests/test_stage7.py`, then runs the Stage 7 pytest
and the autonomous director demo. Its behavior matches Part VII of v1.2,
including reuse of `live_provider` when Part VI is enabled.

### What to collect from a run

- Stage 1: smoke pytest result, selftest result, session-marker message.
- Stage 2: mutation-lab summary and pytest exit code.
- Stage 3: DEV ORACLE table, EVOLUTIONARY SEARCH block, both GATE blocks,
  pytest exit code.
- Stage 4: engine block, Meta-RSI block, final gate block, pytest exit code.
- Stage 6: controller block (per-epoch improvements, evidence status,
  p-value), pytest exit code.
- Optional live part (Part VI): Qwen hypothesis/engine block, live gate status,
  errors.
- Stage 7: `tests/test_stage7.py` pytest summary and exit code, the autonomous
  director block (per-epoch mechanism/source/policy/gate, best program, engine
  evaluations), the final independent gate block (per-size status,
  `acceptance_checked`, reasons, SDM summary), and the honesty lines
  (evidence status, `requires_external_review`, `rsi_established`, stop
  reason).

## Runtime model

The runtime model is `Qwen/Qwen3.5-9B` - a hybrid Gated DeltaNet + Gated
Attention checkpoint with 262k context. The text-only path loads as
`Qwen3_5ForCausalLM` (fallbacks: `AutoModelForCausalLM`,
`AutoModelForImageTextToText`). On Kaggle T4s it runs 4-bit NF4 with float16
compute (Turing has no bf16); thinking is disabled for role calls because
contracts require a single JSON object.

## Validation status

**Static validation (current tree, v1.2):** `AIRA_Genesis_Unified_v1.2.ipynb`
parses (109 cells); all 59 `%%writefile` targets are accounted for (4 YAML
configs + 55 Python modules) and every embedded Python module compiles; the
new and changed Stage 7 modules and cells pass `pyflakes`. Parts I-VI are
unchanged from v1.1 apart from the backward-compatible `evolution/engine.py`
extension (`seed_sources`, `extra_context`).

**Kaggle execution so far:**

- Kaggle runs of the unified notebook have executed through Stage 6:
  `tests/test_stage6.py` reported **11 passed in 0.26s, exit code 0**, and
  Part VI printed `Skipped` when live mode was off. The Stage 6 runtime error
  `ValueError: unknown SDM kind: 'rsi_epoch'` was fixed by registering the
  Stage 6 SDM kinds (commit `b128f17`).
- **Stage 7 (`tests/test_stage7.py` and the autonomous director demo) has not
  been executed yet** - it is statically validated only and needs the v1.2
  Kaggle run.
- The live Qwen3.5-9B path (Part VI and live Part VII) has **not** been run;
  it requires GPU T4 x2, `AIRA_LIVE_QWEN=1` and Hugging Face access (possibly
  `HF_TOKEN` for gated access).
- Earlier-stage pytest summaries and gate blocks from the Kaggle runs have
  not been collected back into this README yet.

---

# Part 2 - Foundation milestone (pretraining)

**Milestone v0.1** - an original language model trained entirely from random
initialization: our own architecture, our own BPE tokenizer, our own data
pipeline, our own pretraining engine, our own evaluation.

The goal of this milestone is not scale. It is to *prove the engine works
correctly*: the model initializes from random weights, learns, validates,
checkpoints, reloads and reproduces.

## Architecture (v0.1)

Decoder-only Transformer:

- Pre-norm residual blocks with RMSNorm
- Rotary position embeddings (RoPE)
- Causal multi-head self-attention (fused `scaled_dot_product_attention`)
- SwiGLU feed-forward
- Tied input/output embeddings

`configs/genesis_40m.json` is the 30M-50M milestone configuration:
**41.6M parameters** (512 d_model, 12 layers, 8 heads, 8192 vocab, 512 ctx).
`configs/smoke.json` is a ~2M parameter configuration used to verify the
engine.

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

Tests (this machine has an old pytest-asyncio plugin incompatible with
pytest 9, hence `-p no:asyncio`):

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

---

# Roadmap

```
Foundation -> Knowledge -> Reasoning -> Reinforcement Learning
          -> Autonomous Research -> RSI -> RAGen -> Successor Models
```

AIRA Genesis Core is the **Foundation** stage; the notebook pipeline covers
the autonomous-research / RSI seed work described above. Full recursive
self-improvement remains a claim to be earned, not assumed.
