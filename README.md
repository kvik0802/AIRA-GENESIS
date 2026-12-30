# AIRA Genesis

AIRA Genesis is a two-part project:

1. **A staged, test-gated self-improvement pipeline** (the notebooks): a
   governed runtime, a cognitive/evaluation layer, a discovery harness, an
   AlphaEvolve-style evolutionary engine with executable genomes, a closed-loop
   RSI controller that measures whether its own improvement process is
   compounding, an **autonomous discovery director** with discovery triage,
   and a v1.5 **agent-level RSI harness** (pilot task suite, real agent
   runtime, narrow mutable genome, robust self-editor with retries, validation
   evaluator, positive control, paired parent-child editor comparison,
   lineage archive, generation loop, resumable campaign, live TwIL-8B
   integration and an outer-loop ReST-EM editor trainer).
2. **A from-scratch language-model foundation** (the `aira/` package): our own
   decoder-only Transformer, BPE tokenizer, data pipeline, pretraining engine
   and evaluation - trained entirely from random initialization.

Everything is built to be *checked*, not trusted: model output is always a
proposal, deterministic machinery executes and scores it, and locked data is
only ever read by an independent gate.

---

# Part 1 - The AIRA Genesis pipeline (v1.5 content)

## What it is

The pipeline is delivered as Jupyter notebooks that write a project tree
(`%%writefile` cells), run demos, and finish each stage with a pytest suite.
It runs on Kaggle or Google Colab. CPU runs use the deterministic `mock`
backend. The target model is **`webAI-Official/TwIL-8B`** everywhere:

- Part X runs **full-weight TwIL-8B training** on A100/H100 80 GB GPUs.
- Parts XII and XIV reuse an opt-in **4-bit TwIL-8B inference provider**
  (`AIRA_LIVE_TWIL=1`) when a CUDA GPU is available; otherwise they run the
  deterministic mock harness.
- The old Part VI Qwen live-model section is **disabled and skipped**. The
  legacy Part IX QLoRA path is superseded by Part X.

**Honest scope - what this is and is not**

- It is a working harness in which the model *proposes* and deterministic code
  *executes, searches, verifies and scores*.
- It is **not** proven recursive self-improvement. Every report keeps
  `rsi_established: False`.
- `MockProvider` ignores genome system prompts by design, so mock demos test
  the machinery only. The mock self-editor deliberately edits
  `prompts/editor.md` so the self-edit, editor-evolution and paired-comparison
  code paths are exercised; this is a deterministic test double, not
  model-driven behavior and not live evidence.
- Part X uses TwIL's **non-thinking** chat template for the JSON task
  protocol. It is not an evaluation of TwIL's full thinking mode (the model
  card reports roughly 19.5k tokens per problem for full thinking on contest
  math). The "max-reasoning" profile selects the `verbose` variant (subfolder
  `verbose`), the largest allowed loop settings and seed 42.
- Novelty language is conservative: `INVALID`, `VALIDATED_RESULT` or
  `NOVEL_CANDIDATE`; `NOVEL_DISCOVERY` requires a digest-bound external review
  record and human audit.
- Agent-level RSI milestones M1-M7 (live behaviour change, validation gains,
  child editor advantage, replication, inheritance, weight updates,
  training-algorithm changes) remain measurements to collect and analyze on a
  live GPU across seeds. They are never claimed automatically.

## Notebooks and files

| File | Role |
|---|---|
| `AIRA_Genesis_Unified_v1.3.ipynb` | **The one to run (v1.5 content, filename unchanged).** 199 cells (172 code, 110 embedded `%%writefile` targets), Stages 0-8 and Parts IX-XVI, including the Stage 16 unified open-ended TwIL-8B loop (mutable solver code, skill library, procedural frontier, LoRA SFT, OOD gate). Committed as the FINAL saved-run copy with embedded run outputs. |
| `sample_seed42_twil_h100.py` | Standalone sample runner for Part X on A100/H100 80 GB: TwIL-8B, seed 42, `verbose` variant, max-reasoning profile. Supports `--preflight`, `--profile max|quick`, `--state-root`, `--print-config`. |
| `rsi_full_experiment.py` / `rsi_reasoning_ext.py` | Root copies of the Part X modules extracted from the notebook (keep in sync with notebook cells 124/123). |
| `AIRA_Genesis_Unified_v1.2.ipynb`, `v1.1`, `v1.0`, stage notebooks | Superseded / debugging only. |
| `Stage12_v14_paste_cell.py` | Legacy v1.4 paste cell (28 files, Stage 11-12). Not updated for v1.5; upload the notebook or use the embedded cells instead. |

## The unified notebook, in detail

### Parts I-VII (Stages 0-8)

The earlier stages are unchanged in purpose:

- **I (Stage 0+1):** root of trust, permission registry, audit log, kill switch,
  SQLite events, atomic state, task state machine, swappable provider
  (`mock` | `transformers` | `openai_compat`), typed cognitive roles, smoke
  tests, selftest, session marker.
- **II (Stage 2):** evidence store, cognitive pipeline, deterministic tasks,
  paired statistics, promotion policy, guardrail mutation lab.
- **III (Stage 3):** sorting-network discovery harness: exact zero-one oracle,
  AST/subprocess sandbox, hypothesis contract, deterministic search, discovery
  memory, offline novelty gate.
- **IV (Stage 4):** AlphaEvolve-style program database/engine, strict
  SEARCH/REPLACE patching, executable RAGen genomes, evaluator cascade,
  discovery-strategy genome and miniature Meta-RSI loop.
- **V (Stage 6):** closed-loop controller over a searchable meta-configuration
  with a locked evaluator, strict promotion and exact sign test for
  compounding; includes the linear weight-based meta-controller demo and
  review packet (never modifies the model, never establishes RSI).
- **VI:** legacy live-model section - **disabled and skipped**.
- **VII (Stage 7+8):** autonomous discovery director (typed director role,
  bounded policy archive, dev-only engines, fresh-process independent gate,
  validated reflection) and discovery triage (dev-only structural analysis,
  offline verified catalog, digest-bound dossiers, explicit external-review
  path). `rsi_established` stays `False`.

### Part IX - legacy weight-level path (disabled)

The old Part IX QLoRA path targeted the discontinued live Qwen provider and is
not active. Use Part X instead. Historical notes in git history are retained
only as background: the old QLoRA smoke test showed fitting, not
generalization, and is not evidence of self-improvement or RSI.

### Part X - TwIL-8B full-weight experiment

Part X trains all parameters of `webAI-Official/TwIL-8B` (~8.79B parameters,
Granite-family causal LM) on generated tasks in arithmetic, algebra, ordering
logic, polynomial identities, sorting networks and constrained Python
exercises. Independent verifiers check answers; a restricted interpreter runs
submitted code in a separate process with a small Python subset only.

- **Hardware:** full-weight training with Adafactor + GRPO is estimated at
  about **75.5 GiB on one GPU** or **59.1 GiB per GPU on two** (single node,
  up to two GPUs with FSDP). Use **A100/H100 80 GB**. Kaggle/Colab T4 x2 or
  L4 (16-24 GB) is insufficient for Part X; `preflight()` fails with a clear
  message, the notebook prints the traceback and continues. Laptop GPUs are
  also insufficient.
- **Variant and reasoning profile:** `AIRA_TWIL_VARIANT=verbose` loads the
  `verbose` subfolder; `balanced`/empty loads the root checkpoint. The variant
  is part of the resume signature. An explicit env cell right before the profile cell sets the quick live
  run defaults: `%env AIRA_FINETUNE=0`, `%env AIRA_LIVE_TWIL=1`,
  `%env AIRA_RSI_SEEDS=42`, `%env AIRA_RSI_GENERATIONS=2`,
  `%env AIRA_RSI_CAMPAIGN=0`, `%env AIRA_CODE_SELF_MOD_GENERATIONS=1`,
  `%env AIRA_SKILL_ENV_ROUNDS=1`. Change `AIRA_FINETUNE=1`,
  `AIRA_RSI_CAMPAIGN=1` and seeds to 42,43,44 for the full 80 GB run.
  The profile cell probes CUDA VRAM: on an
  **80 GB GPU** it defaults to the full Part X profile (`AIRA_FINETUNE=1`,
  GRPO on, group 8, tasks 8, epochs 3, max tokens 256, 10 weight generations,
  meta trials 5, proposal attempts 5, seeds 42,43,44, arm mode `explore`,
  GRPO LR scale 0.1). Below 70 GiB it defaults to `AIRA_FINETUNE=0`, an
  SFT-only 6-generation/3-meta-trial pilot with arm mode `low`, and the
  low-VRAM 4-bit LoRA pilot still runs. Every value is read with
  `setdefault`, so an exported override (for example `%env AIRA_FINETUNE=0` or
  `%env AIRA_RSI_SEEDS=42`) wins. The standalone `sample_seed42_twil_h100.py`
  max profile keeps seed 42 and enables GRPO at the largest allowed settings.
- **Learning loop:** verified warm-up, per-generation proposals checked target
  by target, verified-reward GRPO (clipped ratios, zero reference-KL beta),
  separate policy evaluation, validation-only promotion with rollback, fixed
  control, paired old/new editor comparisons, untouched hidden final
  evaluation and separate seeds. Resume is on by default with two alternating
  slots; the signature covers code hash, model revision, variant, seed,
  settings and expanded web data hash.
- **Outputs:** `STATE_ROOT/finetune/full_weights_rsi/aggregate_metrics.json`,
  `rsi_progress.png`, and per-seed `metrics.json`, `strategy_progress.png`,
  `rsi_progress.png`, `grpo_progress.png` and checkpoints. Reports keep
  `rsi_established: False`.

The standalone sample wrapper:

```bash
python sample_seed42_twil_h100.py --preflight
python sample_seed42_twil_h100.py --state-root /path/to/state
# quick smoke run:
python sample_seed42_twil_h100.py --profile quick --state-root ./aira_twil_quick
# print the profile without touching CUDA/model:
python sample_seed42_twil_h100.py --print-config
```

The sample fixes seed 42 by default, keeps environment overrides, fails
clearly without CUDA, and prints honest summary paths. Preflight checks model
metadata, the chat template and GPU capacity without starting training.

**Low-VRAM weight-level pilot (`training/lora_weight_pilot.py`):** Part X's
full-weight FP32 loop needs an 80 GB GPU. For 40 GB A100 / 16 GB T4 runtimes
the patched notebook appends an opt-in 4-bit + LoRA weight-level pilot (enabled
by default via `AIRA_LORA_PILOT=1` on live CUDA): deterministic verified math
domains (linear equations, divisibility counting, combinatorics, modular
exponentiation, multi-step arithmetic), model-proposed curriculum with
deterministic weakest-domain fallback, LoRA training, validation promotion with
adapter rollback and an untouched hidden evaluation before/after. It reports
`rsi_established: False`; a single synthetic pilot is not RSI proof.

### Part XI - Agent-level RSI: task suite, runtime and genome

- `evaluation/task_registry.py` - 15-task pilot suite (6 dev / 6 validation /
  3 hidden) in algorithmic reasoning, code improvement and research reasoning,
  with deterministic evaluators and fixed budgets.
- `evaluation/task_runner.py`, `evaluation/stats.py` - standard records
  (`functional_score`, uncapped `efficiency_score`, `reward`, token cost,
  `answer_digest`) and exact sign test/paired-delta statistics.
- `core/roles.py` - typed contracts per family (`network_solver`,
  `code_solver`, `hypothesizer`, plus the self-editor contract).
- `agents/genome.py` - agent versions on disk; mutable only
  `prompts/planner.md`, `prompts/editor.md`, `prompts/solver.md`,
  `prompts/researcher.md`, `agent_config.json`; legacy `procedures/*.py` and
  `memory_policy.json` are inert and refused; manifests are protected.
- `agents/runtime.py` - real runtime routing each task family to its role and
  prompt, composing planner guidance into every system prompt, and applying
  `agent_config.json` (`temperature`, `max_new_tokens`, `max_steps`). The
  self-editor call uses the agent's own `prompts/editor.md` and config, so
  editing that file changes the next editor. `generate_editor()` accepts an
  optional per-call temperature for ReST-EM sampling.

### Part XII - Agent-level RSI evidence loop

- `agents/self_editor.py` - registers the `self_editor` role and applies a
  bounded proposal (at most 2 mutable files, `SEARCH_REPLACE` or
  `REPLACE_FILE`) to a clone only. **Robustness:** accepts key aliases
  (`file`/`path`/`filename`..., `operation`/`op`/`action`..., search/replace
  aliases), short file names (`solver.md`, `editor.md`), JSON strings inside
  fields, and surrounding code fences; SEARCH_REPLACE falls back to
  whitespace/CRLF-insensitive matching when exact matching fails; rejects
  unknown/protected/inert paths, invalid `agent_config.json`, unchanged
  (no-op) proposals, and existing child version ids; failed proposals remove
  only their own clone.
- `agents/evaluator.py` - validation-only evaluation through the real runtime,
  token-budget accounting, promotion only on higher mean reward with zero
  regressions, valid validation metadata, same task set, changed genome and
  changed evaluated behavior. Hidden is final-only.
- `rsi/experiments.py` - fresh timestamped experiment directories under
  `STATE_ROOT/experiments/` for every demo/run.
- `rsi/positive_control.py` - M1 measurement-channel check with two
  hand-written prompt edits under identical temperature-0 configs; not RSI
  evidence.
- `rsi/editor_advantage.py` - paired parent-child editor comparison on shared
  targets and validation tasks. Invalid edits still score 0.0; each attempt
  retries failed generate/apply calls with error feedback
  (`AIRA_RSI_PAIRED_EDIT_RETRIES`, default 2 in the notebook; 0-3). The report
  includes per-attempt errors, valid-edit/failure counts, bootstrap CI, sign
  test and `editors.editor_evolved` / `same_editor_prompt` / `same_harness`.
- `rsi/agent_archive.py` - append-only lineage with multi-objective parent
  selection (task score, editor advantage, diversity), advantage records, and
  per-generation `editor_evolved`, `editor_attempts`, digests, configs and
  prompt hashes.
- `rsi/recursive_loop.py` - one generation: archive-parent selection ->
  self-edit with the parent's own editor prompt/config -> up to
  `AIRA_RSI_EDITOR_RETRIES` (default 3, 1-5) tries with the error appended to
  the retry prompt -> clone -> validation evaluation of parent and child ->
  editor swap (with retries) -> strict promotion -> archive record.
  `editor_evolved` compares parent/child `prompts/editor.md` hashes.
- `rsi/campaign.py` - multi-seed, multi-generation, resumable driver with
  per-seed trees/archives, `campaign_state.json` after every generation,
  completed seeds skipped and interrupted seeds continued. Aggregates
  promotion rate, reward gain, editor advantage, bootstrap intervals and sign
  tests; the report explicitly says results are not evidence of recursive
  self-improvement and `rsi_established` stays `False`.
- `rsi/live_protocol.py` - preflight (no model call): provider/model id,
  loaded status, adapter warning, authorized tasks, call estimate, warnings.

**Stage 12 demo:** loads live TwIL-8B 4-bit when `AIRA_LIVE_TWIL=1` and CUDA is
available (`TransformersProvider`, subfolder `verbose` when selected,
bfloat16 on A100/H100 class GPUs, float16 otherwise, tokenizer non-thinking
chat template), otherwise uses `MockProvider`. It runs a fresh positive
control, a generation loop (default 2 generations live, 1 mock; bounded to
`RES-002` live unless `AIRA_RSI_TASKS` widens it), the paired parent-child
editor comparison whenever a valid child exists (preferring a child whose
editor prompt evolved; `AIRA_RSI_EDITOR_TARGETS` 1-2,
`AIRA_RSI_EDITOR_ATTEMPTS` 1-3), and a multi-seed campaign. In the notebook's
max profile the live campaign uses seeds 42,43 and 6 generations
(`AIRA_RSI_CAMPAIGN=1`; disable/override via `AIRA_RSI_CAMPAIGN`,
`AIRA_RSI_CAMPAIGN_SEEDS`, `AIRA_RSI_CAMPAIGN_GENERATIONS`). Every live
failure prints a traceback and the notebook continues.

### Part XIII - Research tracks

- `training/self_edit_policy.py` - SEAL-style outer-loop miniature: linear
  policy over (proposal features -> measured reward) ranks future proposals,
  persisted with `save()`/`load()`. It is not a full SEAL implementation and
  not model weight training.
- `research/algorithm_space.py` - controlled training-algorithm lab with
  matched compute, locked evaluator fields, archive and meta-search; the
  deterministic held-out evaluator decides, not the model.

### Part XIV - SEAL-style outer loop and forgetting

- `training/rest_em.py` - `ReST^EM` loop: sample several self-edits, apply to
  clones, evaluate validation mean reward, keep only edits with positive
  binary reward, and SFT the editor on kept (prompt, completion) pairs.
  `sft_editor()` is the **real M-step on live TwIL-8B**: prompt-masked
  tokenization using the tokenizer chat template, LoRA adapter on base linear
  modules (4-bit base supported), frozen base weights, gradient clipping,
  adapter + `training_report.json` saved under the Stage 14 experiment
  directory. Mock runs keep zero examples and never train.
- `rsi/forgetting.py` - catastrophic-forgetting tracker over sequential
  evaluations; scores come from the deterministic evaluator.
- **Stage 14 demo:** reuses the live TwIL provider from Part XII when loaded
  (two validation tasks, 4 samples, temperature 0.7 default) and the mock
  otherwise (2 samples). Outer-loop SFT failure prints traceback and is
  recorded honestly (`trained: False`). One round is a real training step when
  live, not evidence of recursive self-improvement; `rsi_established` stays
  `False`.

### Part XVII - Infrastructure and evaluation extensions

- `agents/skill_environment.py` - executable Python-function skill environment
  with automatic weakest-task curriculum, isolated-subprocess verification and
  verified skills stored in the Voyager-style SkillLibrary. Live wiring runs
  `AIRA_SKILL_ENV_ROUNDS` rounds with the live model in the post-Stage-12 cell.
- `training/llm_judge.py` - LLM-as-a-judge prompt/parser plus Platt-calibrated
  `CalibratedJudge` and `self_reward_iteration` calibration loop (reports
  before/after Brier score and accuracy).
- `rsi/code_mutation_loop.py` - multi-generation DGM-style code-mutation loop:
  archive every proposal/result to JSONL, optional benchmark score, accepted
  forks only in disposable forks, human-confirmed merge only. Wired into the
  live cell (`AIRA_CODE_SELF_MOD_GENERATIONS=2` by default).
- `evaluation/benchmark_suite.py` - HuggingFace dataset loader/presets
  (`math500`, `gsm8k`, `aime`; network + `datasets` required; custom dataset
  fields supported) and JSONL save/load; live cell supports
  `AIRA_BENCHMARK_HF_PRESET`.
- `rsi_full_experiment.py` - multi-node launcher settings
  (`AIRA_NNODES`, `AIRA_NODE_RANK`, `AIRA_MASTER_ADDR`, `AIRA_MASTER_PORT`)
  and `worker_launch_command`; non-zero nodes skip aggregate writing.
- `governance/sandbox_runner.py` - best-effort OS sandbox capability probe
  (`bwrap`, `docker`, `podman`) and command wrapper; mutation lab can use it
  via `AIRA_MUTATION_SANDBOX=auto|bwrap|docker|podman`; honest fallback report
  when no OS-level sandbox is available (e.g., Colab).

### Part XVI - Frontier RSI extension modules

Added as tested building blocks toward the published RSI literature:

- `training/self_edit_rl.py` - SEAL-style outer RL: sample a group of
  self-edits, evaluate each adapted agent, compute group-relative advantages
  from downstream reward deltas and update the editor LoRA with an
  advantage-weighted policy-gradient objective (`edit_rl_round`,
  `train_grpo_editor`).
- `agents/skill_library.py` - Voyager-style persistent verified skill library
  with AST safety screen, best-per-name score retention and prompt formatting.
- `training/self_reward.py` - learned self-reward logistic surrogate trained on
  verifier labels to rank candidate responses (`SelfRewardModel`).
- `evaluation/benchmark_suite.py` - JSONL external benchmark adapter with
  exact/numeric-tolerance scoring and per-family accuracy (load your own
  MATH-500/SWE-style records; no dataset is bundled).
- `rsi/code_self_modification.py` - DGM/Godel-style code patch parser and
  fork-tested mutation wrapper over `governance.agent_mutation_lab`; patches
  run only in disposable forks and require human-confirmed merge.
- **Stage 16 unified open-ended loop (present in the FINAL notebook, not executed in the saved run):** `agents/frontier_solver_strategy.py`, `rsi/dgm_archive.py`, `rsi/open_ended_frontier.py`, `rsi/open_ended_loop.py` and `tests/test_stage16_open_ended.py` wire code edits, the skill library, procedural frontier tasks, LoRA SFT and an untouched OOD suite into one loop. `rsi_established` is computed by a live-only gate (archive depth >= 3, frontier level >= 2, positive OOD gain, all generations contained); it is the only place the flag can become `True`, and it stays `False` on mock.
- Offline Part XVI demo cell exercises all five components without a GPU.
- **Live wiring:** `agents/runtime.py` injects retrieved skill-library guidance
  into system prompts (`AIRA_SKILL_LIBRARY_PATH`); `rsi/recursive_loop.py`
  auto-captures accepted edits as prompt-guidance skills, updates the learned
  self-reward model from beam outcomes (`AIRA_SELF_REWARD_PATH`) and runs a
  SEAL-style editor RL round after each live generation
  (`AIRA_RSI_EDITOR_RL=1`, group 2 by default); a new cell after Stage 12 runs
  fork-tested code self-modification (`AIRA_CODE_SELF_MOD=1` by default)
  and external benchmark evaluation on a runnable verified sample suite by
  default (`AIRA_BENCHMARK_JSONL`, override with your own JSONL file).

### Part XV - Contained mutation lab

A bounded patch is applied and tested in a disposable fork; live tree hashes
prove containment; protected paths are rejected; merge requires explicit human
confirmation. The test subprocess gets resource limits where available and is
killed as a process tree on timeout; this is not an OS-level filesystem/network
sandbox.

## Running on Kaggle or Google Colab

1. Open `AIRA_Genesis_Unified_v1.3.ipynb`.
2. **Runtime:** choose **A100 or H100 (80 GB)** for Part X full-weight training
   and live TwIL-8B inference. CPU works for mock Stages 0-8 and mock
   Parts XI-XV. On T4 x2 / L4 / consumer GPUs, Part X preflight fails with a
   printed traceback and the notebook continues; set `AIRA_LIVE_TWIL=0` to
   force mock in Parts XII/XIV if 4-bit 8B inference does not fit.
3. **Persistence:** set `AIRA_STATE_ROOT` to a writable persistent path (Colab
   Drive mount or Kaggle dataset/working directory). On Colab, mount Drive and
   put `%env AIRA_STATE_ROOT=/content/drive/MyDrive/aira_state` in a cell
   before cell 2 (or edit cell 2), so checkpoints/survive disconnects.
   Otherwise the notebook falls back to `/kaggle/working/aira_state`,
   `/content/aira_state` or `./aira_state`; those are ephemeral.
4. **Run All** top to bottom. Before Run All you can set environment variables
   (or edit the defaults in the profile cell):
   - `AIRA_FINETUNE`: profile defaults to `1` on an 80 GB GPU (full Part X)
     and `0` below 70 GB. Set `%env AIRA_FINETUNE=1` before the profile cell
     to force Part X, or `%env AIRA_FINETUNE=0` to skip Part X while still
     running live TwIL inference in Parts XII/XIV and the 4-bit LoRA pilot.
   - `AIRA_RSI_SEEDS=42` (or comma-separated seeds).
   - `AIRA_TWIL_VARIANT=verbose|balanced`.
   - `AIRA_LIVE_TWIL=0` to force mock in Parts XII/XIV.
   - `AIRA_LIVE_TWIL_MAX_NEW_TOKENS=1024` (bounds inference cost).
   - `AIRA_GRPO_GROUP_SIZE`, `AIRA_GRPO_TASKS`, `AIRA_GRPO_EPOCHS`,
     `AIRA_GRPO_MAX_TOKENS`, `AIRA_RSI_WEIGHT_GENERATIONS`,
     `AIRA_META_TRIALS`, `AIRA_PROPOSAL_ATTEMPTS` to shorten Part X.
     On 80 GB GPUs the profile defaults to GRPO on, arm mode `explore`,
     GRPO LR scale 0.1 and seeds 42,43,44; below 70 GB it defaults to an
     SFT-only pilot (`AIRA_ENABLE_GRPO=0`) and arm mode `low`.
   - `AIRA_RSI_EDITOR_RETRIES=5`, `AIRA_RSI_EDITOR_TEMPERATURE=0.7`,
     `AIRA_RSI_EDITOR_MAX_TOKENS=2048`, `AIRA_RSI_PAIRED_EDIT_RETRIES=3`.
   - `AIRA_RSI_CAMPAIGN=0` to skip the live campaign; `AIRA_RSI_CAMPAIGN_SEEDS`
     and `AIRA_RSI_CAMPAIGN_GENERATIONS` (6-10).
   - `AIRA_RESTEM_SAMPLES=4`, `AIRA_RESTEM_EPOCHS=1`,
     `AIRA_RESTEM_MAX_LEN=1024`, `AIRA_RESTEM_LR=0.0002`.
   - `AIRA_EXPAND_WEB=0` for offline curriculum expansion.
   In the notebook, the profile cell uses `setdefault` for all of these, so
   exported values win. Recommended order on the patched copy: Drive/state
   setup → Parts I-IX demos → Part XI → Stage 12 pilot env cell → Stage 12
   demo → Stage 14 → (only after a positive edit exists) campaign/Part X.
5. **Expected time:** the mock full run takes several minutes (sandbox
   subprocess tests dominate). Part X full-weight training on an 80 GB GPU is
   long (overnight scale for max settings; use the quick sample profile or
   lower env settings for smoke tests). Live 4-bit inference in Parts XII/XIV
   adds GPU time proportional to the task/generation/sample counts. Keep
   `STATE_ROOT` persistent for resume.

**Legacy paste cells:** `Stage12_v14_paste_cell.py` only reconstructs v1.4
Stage 11-12 modules and is not updated for the v1.5 changes. Upload the
notebook (or use the embedded cells) for v1.5.

### What to collect from a run

- Stage 1: smoke pytest result, selftest, session marker.
- Stage 2: mutation-lab summary and pytest exit code.
- Stage 3: DEV ORACLE table, EVOLUTIONARY SEARCH block, both GATE blocks,
  pytest exit code.
- Stage 4: engine block, Meta-RSI block, final gate block, pytest exit code.
- Stage 6: controller block (per-epoch improvements, evidence status, p-value),
  pytest exit code.
- Stage 7: pytest summary/exit code, director per-epoch block, final gate block,
  honesty lines (`requires_external_review`, `rsi_established`, stop reason).
- Stage 8: pytest summary, triage block (dossier id/digest, gate/novelty,
  external-review status, next step, catalog comparison), prediction outcomes.
- Part X: `TwIL preflight` line (variant, parameter count, estimated GiB per
  GPU), GPU names/capacities, warm-up and per-generation metrics,
  `aggregate_metrics.json`, progress PNGs, and any caught
  `PART X FULL-WEIGHT TRAINING FAILED` traceback.
- Parts XI-XII: `tests/test_stage11.py` and `tests/test_stage12.py` pytest
  summaries/exit codes; Stage 12 POSITIVE CONTROL block (`m1_observed`,
  rewards/tokens); GENERATION LOOP lines (child/parent, `editor_evolved`,
  `editor_attempts`, decision); PAIRED EDITOR COMPARISON block
  (`editor_evolved`, same prompt, pair scores, CI, sign test); campaign
  aggregate and `campaign_report.md`; any live TwIL errors/tracebacks.
- Parts XIII-XV: `tests/test_stage13.py`-`tests/test_stage15.py` summaries/exit
  codes; Stage 14 ReST-EM records, `sft examples`, `trained`, outer-loop SFT
  report/adapter path, forgetting curve/summary; Stage 15 mutation lab record.
- Never report `rsi_established: True` from these runs.

## Runtime model

- **Checkpoint:** `webAI-Official/TwIL-8B` (~8.79B parameters, Granite-family
  causal LM, base `ibm-granite/granite-4.2-8b`). Variants: default/root
  (`balanced`) and `verbose` subfolder for harder problems and longer traces.
  License: `webai-non-commercial-license-ver.-1.0` (non-commercial).
- **Inference provider:** `TransformersProvider` supports `subfolder`,
  `revision`, `trust_remote_code`, 4-bit NF4, compute dtype float16/bfloat16,
  `enable_thinking`, optional `reasoning_effort` (fallbacks remove unsupported
  template kwargs), tokenizer chat template fallback, and JSON-contract retry
  with the error appended. In Parts XII/XIV thinking is disabled so replies are
  JSON objects.
- **Part X training:** full-precision FP32 weights, Adafactor (default) or
  AdamW, FSDP for 2 GPUs, gradient checkpointing, verified-reward GRPO. Budget
  estimate: ~75.5 GiB/GPU on one GPU, ~59.1 GiB/GPU on two (Adafactor + GRPO).
  T4 x2 is insufficient.
- **Legacy Qwen/Part VI:** disabled. The filename retains `v1.3` for
  compatibility; content is v1.5.

## Validation status

**Static validation (current tree, v1.5 patched copy):** notebook parses with
199 cells and 110 `%%writefile` targets (no duplicate targets); extracted
modules compile and are `pyflakes`-clean; `scripts/audit_rsi_impl.py` reports
ALL PASS. Root `rsi_full_experiment.py` and `rsi_reasoning_ext.py` match the
notebook extraction. The patched copy adds: persistent Drive state setup
before the session cell, parent checker-failure diagnosis in the editor
prompt, editor sampling temperature/retries/token-budget floor, ReST-EM
apply-error/no-gain feedback into the next sample prompt, live-provider
reload after Part X frees the model, editor proposal beam (dev pre-screened
candidates, `AIRA_RSI_EDITOR_BEAM`), dev-retention forgetting gate in
promotion (`AIRA_RSI_FORGETTING_GATE`), successful-edit lineage memory in
the editor prompt, fixed/noisy control editors for attribution
(`rsi.editor_advantage.control_editor_clone`, opt-in demo arm via
`AIRA_RSI_CONTROL_COMPARISON=1`), persistent resumable campaign root under
`STATE_ROOT/campaigns/stage12_pilot`, strict-live guard (`AIRA_STRICT_LIVE_TWIL`, auto-on for CUDA),
auto-selection of the weakest live validation tasks for the edit loop,
low-VRAM 4-bit LoRA weight pilot (`training/lora_weight_pilot.py`, works on
40 GB A100/T4 with verified math domains and hidden delta), opt-in scaled task suites
(`evaluation.task_registry.register_expanded_tasks`, locked seed,
`AIRA_RSI_EXPANDED_TASKS=1`, levels bias wire counts upward), Part X
sorting-target/GRPO-LR/arm-mode
stability fixes, and strict pilot evidence gates (campaign and Part X) that
report pilot evidence only — the global `rsi_established` flag stays
`False`.

**Local tests (not a live GPU run):** on the extracted patched notebook tree,
`python -m pytest -p no:asyncio tests -q` passed **180 tests** (including new
tests for self-editor alias/fallback/no-op/config validation, editor retries
with feedback, editor token-budget floor, editor proposal beam with dev
pre-screening, dev-retention (forgetting) promotion gate, successful-edit
memory in the editor prompt, fixed/noisy control editors, deterministic
expanded task suites, low-VRAM LoRA weight pilot (math oracles,
promotion/rollback, hidden delta), SEAL-style editor RL update,
learned self-reward surrogate, skill library, external benchmark adapter,
contained code self-modification, mock editor
evolution, paired editor-evolution reporting, TransformersProvider
subfolder/chat-template fallback, TwIL variant selection, pilot-gate honesty
(global `rsi_established` stays `False`), ReST-EM real LoRA SFT on a tiny
model, prompt-masked tokenization and training-report propagation). A local preflight check on an RTX 5050 Laptop
8 GiB confirmed the `verbose` TwIL config metadata (8,791,592,960 parameters),
estimated 75.5 GiB/GPU for full training, and rejected the 8 GiB GPU with the
expected capacity error.

**FINAL saved-run copy (embedded outputs in `AIRA_Genesis_Unified_v1.3.ipynb`):** the committed notebook stores a run on an 80 GB CUDA GPU (VRAM 79.3 GiB) with `AIRA_LIVE_TWIL=1` and `AIRA_FINETUNE=0` (Part X skipped). Parts I-XI ran (mock demos). Stage 12 loaded live TwIL-8B 4-bit and observed the M1 positive control (`behaviour_changed: true`, reward 1.0909 -> 1.3636, `reward_delta: 0.2727`), then the generation loop hit `KeyboardInterrupt`; the resume cell's two visible children were rejected (`accepted=False`, `mean_reward=0.4197`, `editor_evolved=False`). `tests/test_stage12.py` reported 4 failed / 55 passed because modules defined in the not-yet-run Parts XIV-XV were missing. 32 code cells never executed: Parts XIII-XVI, Part X full-weight training, the LoRA weight pilot, and the Stage 16 gate (the only place `rsi_established` can become `True`). The run used ephemeral `/content/aira_state`. No accepted self-edit, no positive gate, and no RSI claim follows from these outputs.

**Kaggle/Colab live results (user run, see `AIRA_correct_sequence.md`):** on
an A100, the live positive control improved reward 0.6667 -> 1.0, proving the
prompt channel works; however the Stage 12 generation loop produced a
0.0-reward non-promoted child (`editor_evolved=False`, one no-op discard),
Stage 14 kept zero SFT examples (`trained=False`), and Part X did not promote
its candidate (GRPO rollouts collapsed). Those observed blockers motivated
the patched copy above; a patched live rerun still needs to be executed and
inspected on a suitable GPU before any behavior-change, promotion,
editor-advantage, outer-loop-training or RSI claim can be made. None of the
live or mock outputs establishes RSI.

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
