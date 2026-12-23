# AIRA Genesis

AIRA Genesis is a two-part project:

1. **A staged, test-gated self-improvement pipeline** (the notebooks): a
   governed runtime, a cognitive/evaluation layer, a discovery harness, an
   AlphaEvolve-style evolutionary engine with executable genomes, a closed-loop
   RSI controller that measures whether its own improvement process is
   compounding, an **autonomous discovery director** that closes the loop
   around a local Qwen model, RAGen genomes and the locked independent gate,
   a **discovery triage** layer with digest-bound dossiers and an explicit
   external-review path for the reserved `NOVEL_DISCOVERY` label, and a v1.4
   **agent-level RSI harness** (pilot task suite, real agent runtime, narrow
   mutable genome, self-editor, validation evaluator, fresh experiment
   directories, positive control, paired editor advantage, lineage archive and
   generation loop) that measures self-edits around frozen Qwen.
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
- Stage 8 makes the claim boundary executable. Every gated candidate gets a
  digest-bound dossier with dev-only structural analysis (layers,
  irredundancy, pruning, certificate) and a comparison against an offline
  verified reference catalog. The automated path can reach `NOVEL_CANDIDATE`
  at most; `NOVEL_DISCOVERY` is attached only by `apply_external_review()` with
  a complete, digest-bound review record supplied explicitly by a caller, and
  reviewer independence still has to be audited by humans.
- The default run uses the `mock` backend, which exercises the harness, not
  Qwen's creativity. The live-model path is the optional Part VI, reused by
  Part VII with a smaller budget when enabled.
- Agent-level RSI (Parts XI-XV) is **not established**. v1.4 contributes a
  real agent runtime, an honest measurement channel and a bounded self-editor
  around frozen Qwen. `rsi_established` always stays `False`; `MockProvider`
  ignores genome system-prompt edits by design (its research mock only copies
  the task's dev n into the typed test sizes), so the Stage 12 positive
  control reports no behaviour change on mock. M1 (a prompt edit changes
  actual model behaviour) requires a live Qwen run; M2-M7 (validation gains,
  child editor advantage, replication, inheritance, weight updates,
  training-algorithm changes) remain open.

## Notebooks

| File | Role |
|---|---|
| `AIRA_Genesis_Unified_v1.3.ipynb` | **The one to run (v1.4 content).** Stages 0-8 + optional live Qwen + agent-level RSI track (Parts IX-XV: real agent runtime, task suite, self-editor, positive control, editor advantage, archive/generation loop, multi-seed campaign), in one top-to-bottom notebook (167 cells). |
| `AIRA_Genesis_Unified_v1.2.ipynb` | Superseded: v1.3 feature set without the v1.4 agent-level runtime (160 cells). |
| `AIRA_Genesis_Unified_v1.1.ipynb` | Superseded: Stage 7 autonomous director without the Stage 8 triage layer (109 cells). |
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
  generator, with mutation, crossover, span crossover, recombination,
  decomposition and novelty seeds. v1.3 expands the genome space (relative
  gaps such as `fifth`, `sixth`, `two_thirds`; repeats such as `n_minus_1`,
  `quarter_ceil`) and suppresses adjacent duplicate comparators at compile
  time.
- `evolution/evaluator.py` - the evaluator cascade: AST screen -> quick dev
  oracle -> full dev oracle -> optional fresh-process reproduction.
- `evolution/engine.py` - the AlphaEvolve-style loop: seed evaluation,
  Qwen/mock proposals through the `hypothesizer` role, RAGen genome proposals,
  a strict unique-evaluation budget, and island migration. It also accepts
  optional caller-supplied seed programs (`seed_sources`) and extra prompt
  context (`extra_context`), which Stage 7 uses to inject the director's
  generator and dev-only research context (backward compatible). v1.3 adds
  caller-controlled RAGen search rates (`mutation_rate`, `crossover_rate`,
  `novelty_rate`), span/recombination operator selection, provider-stat
  deltas and patch/fresh-check counters in the run summary.
- `evolution/strategy.py` - the discovery-strategy genome (8 executable
  fields) that drives a budgeted campaign, plus the miniature Meta-RSI loop
  that evolves strategies at equal budget. v1.3 adds an `intensity` control to
  mutation and a deterministic `novel_strategy_genome()` restart seed.

Demos: generator evolution on dev sizes (budget 24), the Meta-RSI loop
(budget 12, dev tasks 6 and 8), and the fresh-process final gate on dev +
locked acceptance. Ends with pytest.

### Part V - Stage 6: closed-loop self-improvement controller

`rsi/controller.py` turns the four requirements of an RSI loop into
executable machinery around the Stage 4 strategy genome:

1. **Searchable self-modification space** - strategy genomes plus a *meta
   configuration* (`strategy_population`, `strategy_generations`,
   `elite_fraction`, `exploration_step`, and in v1.3 `mutation_intensity`,
   `crossover_probability`, `restart_patience`) that changes how the strategy
   search itself runs.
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

Controller state (epochs, best strategy, meta configuration, meta history,
restart/injection counters, RNG state) and the evaluation cache are
JSON-persisted and signature-scoped, so the loop resumes across Kaggle
sessions. The demo runs 6 epochs on dev n=5; the test suite covers the locked
evaluator, exact p-values, statuses, strict promotion, adaptation direction,
bounded/deterministic epochs and resume. A diagnostics plot cell visualises
per-epoch improvements, running best, warm-start vs best fitness, the
meta-configuration actually used and the exact sign-test verdict. A final
miniature "weight-based meta-controller" experiment trains a small linear
model on the run's own history, uses those weights to pick the next
meta-configuration and tests that choice under the same locked evaluator - it
does not modify Qwen or any model weights and cannot establish RSI. A
replication cell then runs two seeds on tuning sizes, measures the tuned vs
baseline strategy on held-out dev sizes, trains the surrogate on the pooled
history and tests it on a held-out size, and writes an `rsi_review_packet.json`
that explicitly requires independent review.

### Part VI - Optional live model run (OFF by default)

Auto-enabled when CUDA is available; `AIRA_LIVE_QWEN=1`/`0` forces it
on/off. On CPU every cell prints `Skipped`. The checkpoint is selected by
`AIRA_LIVE_MODEL`; this trial defaults to `webAI-Official/TwiL-8B`, while
`Qwen/Qwen3.5-9B` is the previously validated path. `AIRA_LIVE_MODEL_REVISION`
pins a revision, and `AIRA_TRUST_REMOTE_CODE=1` opts into remote code (off by
default). When enabled it:

1. installs `transformers>=4.57`, `accelerate`, `bitsandbytes`,
   `safetensors`, `huggingface_hub`;
2. downloads the selected checkpoint to the scratch location with the most
   free space;
3. points `config/model.yaml` at the local model;
4. asks the live model for a `hypothesizer` proposal, runs the Stage 4 engine
   with live proposals (small dev-only budget), records the run in the SDM;
5. runs the independent fresh-process gate on dev + locked acceptance;
6. always restores `backend: mock` in a `finally` block.

### Part VII - Stage 7 + Stage 8: autonomous discovery director and discovery triage

`autonomy/` adds the autonomous layer on top of the Stage 3/4/6 APIs instead
of replacing them:

- `autonomy/policy.py` - a bounded, searchable discovery policy
  (`islands`, `population_size`, `genome_population`, `llm_every`,
  `prompt_inspirations`, and in v1.3 the RAGen rates `mutation_rate`,
  `crossover_rate`, `novelty_rate`). Fixed evaluator fields (`dev_sizes`,
  `acceptance_sizes`, `engine_budget`, `budget`, `seed`, `provider`, ...) are
  rejected. Adaptation is deterministic: a promoted epoch exploits (smaller
  populations, fewer model slots, less mutation/novelty), a failed epoch
  explores (larger populations, more inspirations, more model slots, more
  mutation/crossover/novelty).
- `autonomy/director.py` - registers the `director` role with Qwen/mock. The
  model returns a falsifiable hypothesis, an executable `build_network(n)`
  generator (or a SEARCH/REPLACE patch against the current best generator) and
  a policy. Responses are contract-validated, AST-screened and
  policy-clamped; any failure falls back to a deterministic sandbox-safe
  generator with the error logged. Reflections are validated against the typed
  `ReflectionReport` contract, and `assess_prediction()` records an automated
  dev-only check (`NO_CANDIDATE`, `FALSIFIED_ON_DEV`, `NOT_FALSIFIED_ON_DEV`,
  `UNVERIFIED_ON_DEV`) that never pretends to prove the prose prediction.
  Structured predictions (`metric`, `sizes`, `minimum_required_wins`) are
  checked numerically against the dev per-n summary; free text keeps the
  dev-only fallback.
- `autonomy/loop.py` - one epoch is **observe -> propose -> search -> verify
  -> reflect -> adapt**:
  1. the director sees only dev campaign results, the current best generator,
     locked policy fields, verified SDM lessons and previous prediction
     outcomes;
  2. the director's generator seeds the Stage 4 AlphaEvolve-style engine,
     which also evolves RAGen executable genomes (mutation, crossover, span
     crossover, recombination, novelty) under a fixed dev-only budget and the
     policy's search rates;
  3. the best verified dev generator is promoted only if its dev cost tuple
     strictly improves;
  4. the independent Stage 3 gate re-executes the best generator in fresh
     processes on dev + the locked acceptance split 11..14;
  5. the gated candidate is triaged (Stage 8), the reflection is recorded in
     the SDM, and lineage runs
     `problem -> hypothesis -> search -> candidate -> verification -> novelty
     -> dossier` plus `note` records;
  6. the controller adapts its policy and stops on epoch budget, patience
     (`NO_DEV_IMPROVEMENT`), the director's stop flag, or a
     `NOVEL_CANDIDATE` (`NOVEL_CANDIDATE_REQUIRES_EXTERNAL_REVIEW`).
- Parent policies are selected Darwin-Godel-Machine style from a bounded
  policy archive: weight = sigmoid(score) x 1/(1+children), so strong and
  under-explored lineages both keep a non-zero chance (v1.3).
- An ablation cell compares archive selection (`dgm`) with greedy
  carry-over (`greedy`) on the same short protocol and prints the
  policy lineage each mode produces.
- State is saved atomically to `STATE_ROOT/autonomy/state.json` (including the
  policy archive, last dossier and dossier list) and the signature-scoped
  engine database
  under `STATE_ROOT/autonomy/engine_*`. `resume=True` continues an existing
  signature.

Honest limits: the loop never emits `NOVEL_DISCOVERY` automatically, and its
result always reports `claim: AUTONOMOUS_DISCOVERY_PIPELINE_ONLY` with
`rsi_established: False`. A `NOVEL_CANDIDATE` is a verified construction below
the dated offline best-known snapshot and is a trigger for external prior-art
audit, not an established discovery. The mock demo proves the control flow,
sandboxing, gating and persistence; whether Qwen produces useful research
proposals and policies requires the live GPU run. Policy adaptation is
deterministic from the promotion outcome; the model's reflection is logged and
feeds the next prompt, but it does not itself rewrite the controller.

#### Stage 8 discovery triage

Four modules extend `discovery/` for the post-gate path:

- `discovery/analysis.py` - exact dev-only structural analysis: greedy
  parallel layers, per-comparator irredundancy (remove and re-verify), greedy
  pruning, and a certificate bundling size/depth/layers/essentials. It never
  reads acceptance problems and never emits a novelty verdict.
- `discovery/catalog.py` - an offline verified reference catalog (Batcher,
  insertion, bubble and the four RAGen seeds) with source/genome matching and a
  per-dev-`n` cached best reference. Comparison with a candidate is a triage
  signal, not a novelty claim.
- `discovery/dossier.py` - SHA-256 artifact digests over a canonical artifact,
  dossier persistence under `STATE_ROOT/discovery/dossiers/`, and strict
  external-review validation (required fields, strict `independent: true`,
  digest match, verdict in `CONFIRMED_NOVEL` / `NOT_NOVEL` / `INCONCLUSIVE`).
  `apply_external_review()` is the only code path that can attach
  `NOVEL_DISCOVERY`, and only to a `NOVEL_CANDIDATE` dossier.
- `discovery/prior_art.py` - prior-art bookkeeping for that review: builds the
  query/source/human-step plan for a candidate and validates a digest-bound
  review record (reviewer, attested independence, verdict, sources,
  rationale). It cannot perform the search or verify independence; a valid
  record only requests `NOVEL_DISCOVERY` and stays subject to human audit.
- `discovery/pipeline.py` - one reproducible triage path: dev-only analysis,
  catalog comparison, optional independent gate, dossier with the exact next
  required step. The loop reuses the gate it already ran (`run_gate=False`) so
  acceptance is never executed twice for one candidate.

### Part IX - Experimental: weight-level improvement by QLoRA

The weight-level path, as an explicit opt-in scaffold: it fine-tunes the live
Qwen provider with a LoRA adapter on generators this run already verified
(prompt-masked, contract-formatted), saves the adapter under
`STATE_ROOT/finetune/`, and checks held-out contract validity (dev n = 9, 10)
before and after. It runs only when the live provider is loaded **and**
`AIRA_FINETUNE=1`; the base model is never modified. It has been executed
on Kaggle (T4 x2). A first adapter run (2 held-out prompts) flipped one
prompt to valid; a stricter measurable protocol (train on n = 4..7, then
contract-validity rate over 6 sampled generations on held-out n = 8..10)
showed **no held-out improvement: 0/6 -> 0/6, rate delta 0.0** while the
training loss fell 0.98 -> 0.74. That is fitting, not generalization. The
adapter path is a smoke test, not evidence of model self-improvement or
RSI.

### Part X - Experimental: the generation loop

The closest honest version of the RSI experiment: each generation
proposes generators with the live model, keeps only oracle-verified
ones, trains the adapter on a fixed seed corpus plus that
self-generated corpus, and measures held-out validity. Because
generation k+1 starts from generation k's adapter, an increasing
delta is the first hint of meta-improvement. It is opt-in
(`AIRA_FINETUNE=1`, GPU) and has never been executed; a 6-sample
rate cannot establish RSI.

### Part XI - Agent-level RSI: task suite, typed contracts, real runtime and narrow genome (v1.4)

Track 1 improves the **harness** around a **frozen** Qwen, never its weights.

- `evaluation/task_registry.py` - a 15-task pilot suite (6 dev / 6 validation /
  3 hidden) in three families (algorithmic reasoning, code improvement,
  research reasoning), all on dev wire counts, with deterministic evaluators
  and fixed budgets. Every record reports `functional_score`,
  `efficiency_score`, `reward = functional + efficiency`, plus a `detail`
  block with `beats` / `matches` / `worse`. Efficiency is **uncapped**:
  beating the Batcher baseline or the size cap earns > 1.0. Research
  predictions are checked against the Batcher baseline through the typed
  `test` (`metric`, `operator`, `sizes`, `minimum_required_wins`) instead of
  prose: a checkable test needs a generator artifact, distinct dev sizes in
  4..14 that include the task's own n, and a task-n win, so a trivial small
  size or a win at another size cannot earn credit.
- `evaluation/task_runner.py` - runs any agent callable over task splits and
  returns standard records (scores, reward, execution time, token cost,
  `answer_digest`, `status`) plus a summary with `mean_reward` and
  per-family counts.
- `evaluation/stats.py` - exact two-sided sign test and paired-delta summary,
  shared by the multi-seed campaign and paired provider evaluation. A small
  p-value on a tiny suite is a signal, never RSI evidence.
- `core/roles.py` - dedicated typed contracts per family: `network_solver`
  (`NetworkAnswer.comparators`), `code_solver`
  (`GeneratorAnswer.generator_code`) and `hypothesizer` (`HypothesisRecord`
  with typed `HypothesisTest | None`). Test sizes and win counts are strict
  integers, so booleans and numeric strings are rejected.
- `agents/genome.py` - an agent version on disk: protected `manifest.json`;
  mutable **only** `prompts/planner.md`, `prompts/solver.md`,
  `prompts/researcher.md`, `prompts/editor.md` and `agent_config.json`.
  `procedures/*.py` and `memory_policy.json` are inert legacy files and are
  **not** mutable; no directory prefix is mutable, traversal/parent paths are
  rejected, version ids must be single directory names, and alias spellings
  like `prompts//solver.md` normalize to the canonical key. The base model is
  not part of the genome.
- `agents/runtime.py` - the real runtime: routes each task family to its role
  and prompt file, composes `prompts/planner.md` guidance into every system
  prompt, and passes `temperature` / `max_new_tokens` / `max_steps` from
  `agent_config.json` on every provider call. With `max_steps > 1` it runs a
  bounded generate -> deterministic check -> repair loop, feeding back the
  checker's failure detail (the model never judges itself); `max_steps=1` is
  exactly one call. The self-editor call uses the agent's own
  `prompts/editor.md` and config, so editing the harness can change the
  editor itself.

### Part XII - Agent-level RSI: self-editor, evaluator, positive control, editor advantage, archive and generations (v1.4)

The Track 1 loop on frozen Qwen:

- `agents/self_editor.py` - registers the `self_editor` role; validates a
  bounded proposal (at most 2 mutable files, `SEARCH_REPLACE` or
  `REPLACE_FILE`) and applies it only to a clone, never to the live tree,
  protected paths or inert legacy files. A child version id must be new, so
  an existing version is never overwritten, and a failed proposal removes
  only its own clone.
- `agents/evaluator.py` - evaluates through the real `AgentRuntime` on the
  **validation** split by default (dev is diagnosis only; hidden is
  final-only via `evaluate_hidden_final`), measures real provider token
  deltas, enforces `token_budget`, and promotes only on a higher `mean_reward`
  with zero regressions, both parent and child budgets respected, and no
  dev/hidden selection. Unknown task ids and hidden tasks requested outside
  `evaluate_hidden_final` raise instead of silently scoring zero.
  `paired_provider_eval()` evaluates the same agent and tasks with two
  providers (e.g. base vs adapter), reporting per-task reward deltas, per-family
  summaries and an exact sign test for the weight-level track.
  `adapter_disabled_view()` exposes the same loaded model with its LoRA
  adapter temporarily disabled, so base and adapted weights can be compared
  without loading a second model.
- `rsi/experiments.py` - fresh timestamped experiment directories under
  `STATE_ROOT/experiments/` (agents, archive, logs, artifacts) so no stale
  archive or old agent lineage leaks into a new run.
- `rsi/positive_control.py` - the **M1 positive control**: hand-written
  `REPLACE_FILE` edits to `prompts/solver.md` and `prompts/researcher.md`
  under identical `temperature=0.0` configs, evaluated on the same validation
  tasks. It records prompt hashes, config, per-task answer digests, reward and
  tokens. On `MockProvider` it honestly reports no behaviour change (mock
  answers do not depend on system prompts); on a prompt-sensitive/live model
  it tests whether edits change actual answers. `m1_observed` reports
  `tasks_changed` / `tasks_total` / `families_changed`, and the report records
  the model id. It rejects unknown task ids and never uses the hidden split.
  It is a measurement-channel check, not self-improvement.
- `rsi/editor_advantage.py` - paired parent-vs-child editor comparison on
  shared target agents and validation tasks using the real runtime
  (`paired_agent_editors`); invalid edits score 0.0, an evaluation failure
  after a valid edit is recorded instead of aborting the pair, and a
  bootstrap confidence interval plus an exact sign test are reported. A
  positive interval excluding zero is a proposed gate, not proof. Target
  selection reads lineage `mean_reward` as well as an explicit `reward`, and
  `independent_targets()` loads real archived versions while excluding the
  editors. The older `paired_experiment` is retained for pure math tests.
- `rsi/agent_archive.py` - append-only lineage with multi-objective parent
  selection (task score, editor advantage, diversity) over non-demo,
  non-error records; `best()` and per-agent parent `lineage()` expose
  inheritance, child/parent digests are stored, and
  `record_advantage()`/`advantage_records()` keep paired editor reports.
  `demo_only` records are never selected.
- `rsi/recursive_loop.py` - one generation: archive-selected parent ->
  self-edit using the parent's own editor prompt/config (one retry feeding
  back a failed edit; invalid children discarded) -> clone -> validation
  evaluation of parent and child -> editor swap -> strict promotion -> lineage
  record with real token cost, parent/child digests, configs and prompt
  hashes. Selection is validation-only, and an archived parent missing from
  disk is discarded instead of crashing the loop.
- `rsi/campaign.py` - multi-seed, multi-generation driver with resume: each
  seed has its own agents tree and lineage archive, `campaign_state.json` is
  rewritten after every generation, completed seeds are skipped on a rerun and
  an interrupted seed continues from its archive. It aggregates promotion
  rate, reward gain and editor advantage with bootstrap intervals across
  seeds, runs an exact sign test on the pooled gains/advantages, and writes
  `campaign_report.md`. The claim stays `AGENT_LEVEL_SELF_IMPROVEMENT_ONLY`
  and `rsi_established` stays `False`.
- `rsi/live_protocol.py` - preflight before GPU spending: reports whether a
  live model is actually loaded, whether a LoRA adapter is attached, the
  authorized control/loop tasks, a rough model-call estimate and warnings. It
  never calls the model and never claims a result. Stage 12 prints this plan,
  and an opt-in live campaign (`AIRA_RSI_CAMPAIGN=1`, with
  `AIRA_RSI_CAMPAIGN_SEEDS` / `AIRA_RSI_CAMPAIGN_GENERATIONS`) reuses it.

The Stage 12 demo uses fresh experiment directories (positive control;
generation plus paired editor advantage; multi-seed campaign, mock by
default and live opt-in). On
mock it prints no M1 behaviour change
and no promotion. On live Qwen the positive control covers every validation
task by default (`AIRA_RSI_CONTROL_TASKS` narrows it), while the generation and
paired editor-advantage loop stays on `RES-002` (`AIRA_RSI_TASKS` widens it) to
bound GPU calls; `AIRA_RSI_EDITOR_ATTEMPTS` (1-3) and
`AIRA_RSI_EDITOR_TARGETS` (1-2) widen the paired run. The old synthetic
weak/strong score block and the shared `STATE_ROOT/agent_rsi` directory are
removed.

Part XIII contains two research tracks in miniature: a SEAL-style self-edit
policy that learns from edit outcomes (one linear model only, persisted with
`save()`/`load()`) and a training-algorithm lab with a parameterized
optimizer/loss/curriculum, an independent held-out evaluator under matched
compute, an experiment archive, locked evaluator fields that proposals cannot
set, and a small outer `meta_search` loop that selects on one split and
reports on a different held-out split.

### Part XIV - SEAL-style outer loop and forgetting measurement

- `training/rest_em.py` - a `ReST^EM` outer-loop scaffold: sample several
  self-edits for one context, evaluate the adapted agents on the validation
  `mean_reward`, keep only positive-reward edits and SFT the editor on those
  prompt/completion pairs (training is injected; the mock demo keeps 0
  examples, so no SFT runs).
- `rsi/forgetting.py` - catastrophic-forgetting tracker: after sequential
  updates it records scores on a fixed dev task set and reports retention and
  per-task drops. On mock the agent answers are identical, so the curve is
  flat; a real round needs Qwen.
- The Stage 14 demo uses the live Qwen provider when it is loaded (one
  validation task, one sample, one version in the forgetting tracker) and the
  mock otherwise (all validation tasks, two samples, three versions). Neither
  piece is evidence of self-improvement: rewards come from deterministic
  evaluators, and a forgetting curve is a diagnostic, not a capability claim.

Part XV implements contained self-modification: the agent proposes a
bounded patch to a mutable harness file, it is applied and tested in a
disposable fork, and the live tree is hashed before/after to prove it did
not move. Protected paths are rejected and the system never auto-merges;
a reviewed fork can only be merged by a human supplying the explicit
`MERGE_REVIEWED_FORK` confirmation.

The test subprocess runs in its own process group/session, receives POSIX
CPU/core/file-size limits where available, and is killed as a process tree on
timeout. `isolation_capabilities()` reports explicitly that there is **no**
filesystem or network namespace and no OS-level sandbox - the containment is a
disposable fork plus path checks plus subprocess/resource control, not a
container.

Training examples preserve the target (the prompt is truncated first), use the
same Qwen chat template as inference, and assert that every example has
supervised answer tokens. Generation uses a 512-token budget, and each reply is
classified as `generation_truncated`, `json_invalid`, `schema_invalid`,
`code_invalid`, `execution_timeout`, `execution_error`, `functional_failure`,
`performance_failure` or `success` after the full oracle chain.

## Running on Kaggle

1. Upload `AIRA_Genesis_Unified_v1.3.ipynb` (v1.4 content) as a new notebook.
2. Accelerator: **CPU** suffices for Parts I-VI and Part VII in mock mode;
   choose **GPU T4 x2** only to enable Part VI and the live Part VII / Stage 12
   runs that reuse its provider.
3. Persistence: attach a writable Kaggle dataset or Drive path, or set
   `AIRA_STATE_ROOT`. Otherwise state falls back to ephemeral
   `/kaggle/working/aira_state`. Stage 11, 12 and 14 demos always create new
   timestamped directories under `STATE_ROOT/experiments/`, so stale archives
   never leak into a new run.
4. **Run All**, top to bottom. On GPU T4 x2 the live Qwen section runs
   automatically (HF access; possibly `HF_TOKEN`); `AIRA_LIVE_QWEN=0` forces
   the deterministic mock path. Weight-level adapter training stays off even
   on GPU unless you also set `AIRA_FINETUNE=1`. On live Qwen the Stage 12
   positive control covers all validation tasks by default
   (`AIRA_RSI_CONTROL_TASKS` narrows it), the generation/paired loop uses
   `RES-002` (`AIRA_RSI_TASKS` widens it), and
   `AIRA_RSI_EDITOR_ATTEMPTS` (1-3) / `AIRA_RSI_EDITOR_TARGETS` (1-2) widen
   the paired editor-advantage run. A live multi-seed campaign is opt-in via
   `AIRA_RSI_CAMPAIGN=1` (plus `AIRA_RSI_CAMPAIGN_SEEDS` /
   `AIRA_RSI_CAMPAIGN_GENERATIONS`); it spends real GPU budget.
5. Expect several minutes: the evaluator cascade, genome checks, the dev-only
   catalog reference and the Stage 7 gate launch fresh sandbox subprocesses.
   Lower the demo `budget` values to shorten it; live Qwen calls are much
   slower than mock calls, and the Stage 12 live run performs a bounded number
   of calls (positive control + one generation + paired editor advantage).

**Already have an older notebook open on Kaggle?** No re-upload is needed:

- from **v1.3**: `Stage12_v14_paste_cell.py` is a single self-contained cell.
  Add it as one new cell at the end of the notebook and run it (or run it in
  the current session after Parts I-XII). It writes the 19 changed/new v1.4
  modules, rebinds an already-loaded `live_provider` to the v1.4 provider
  class without reloading the model, runs `tests/test_stage11.py` +
  `tests/test_stage12.py`, and executes the v1.4 Stage 12 demo (positive
  control, one generation, paired editor advantage) in fresh experiment
  directories. Its behavior matches the Stage 12 demo of the v1.4 notebook.
- from **v1.2**: `Stage8_paste_cell.py` is a single self-contained cell. Add
  it as one new cell at the end of the notebook and **Run All** (or run it in
  the same session after Parts I-VII). It writes the 41 changed/new v1.3
  modules, runs the Stage 7 + Stage 8 pytest suites and the autonomous
  director demo with triage output, including reuse of `live_provider` when
  Part VI is enabled. Then run `Stage12_v14_paste_cell.py` to reach v1.4.
- from **v1.1**: `Stage7_paste_cell.py` brings you to v1.2 first; then use the
  Stage 8 cell and the v1.4 cell above.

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
  director block (per-epoch mechanism/source/policy/search rates/gate/
  prediction, best program, engine evaluations), the final independent gate
  block (per-size status, `acceptance_checked`, reasons, SDM summary), and the
  honesty lines (evidence status, `requires_external_review`,
  `rsi_established`, stop reason).
- Stage 8: `tests/test_stage8.py` pytest summary and exit code, the Stage 8
  triage block (dossier id/digest, gate and novelty status, external-review
  status, next required step, catalog comparison, honesty flags) and the
  prediction-check outcomes.
- Stage 11-12: `tests/test_stage11.py` + `tests/test_stage12.py` pytest
  summary and exit code, the Stage 12 positive-control block
  (`m1_observed`: `behaviour_changed`, `reward_delta`, `correct_delta`;
  baseline/edited reward and token totals; prompt hashes/config), the
  generation-loop summaries/decision/archive, the paired editor-advantage
  block (`same_editor_prompt`, `same_harness`, pair scores, bootstrap CI), and
  the mock multi-seed campaign aggregate (promotion rate, reward gain,
  editor-advantage CI, `rsi_established`).
- Stage 13-15: `tests/test_stage13.py`–`tests/test_stage15.py` pytest
  summaries and exit codes, Stage 14 ReST-EM/forgetting summaries, and Stage
  15 probes/battery/fork digest summary.

## Runtime model

The live checkpoint is configurable with `AIRA_LIVE_MODEL`. This trial
defaults to `webAI-Official/TwiL-8B`; `Qwen/Qwen3.5-9B` is the previously
validated path. Qwen3.5-9B is a hybrid Gated DeltaNet + Gated Attention
checkpoint with 262k context; its text-only path loads as
`Qwen3_5ForCausalLM` (fallbacks: `AutoModelForCausalLM`,
`AutoModelForImageTextToText`). The loader tries the same fallback chain for
any checkpoint, and a tokenizer without a chat template falls back to a plain
instruction prompt. On Kaggle T4s the model runs 4-bit NF4 with float16
compute (Turing has no bf16); thinking is disabled for role calls because
contracts require a single JSON object.

## Validation status

**Static validation (current tree, v1.4):** `AIRA_Genesis_Unified_v1.3.ipynb`
parses (167 cells); all 93 `%%writefile` targets are accounted for (4 YAML
configs + 89 Python modules) with no duplicates or duplicate cell ids, the
YAML configs parse, and every embedded Python module compiles. The extracted
module tree is `pyflakes`-clean. The Part I setup cell now creates `agents/`,
`training/` and `autonomy/` before Parts XI-XV write into them (`%%writefile`
does not create directories). `Stage12_v14_paste_cell.py` parses; its 28-file
compressed payload decodes byte-for-byte to the v1.4 changed/new modules
(checked against the diff from baseline `92a66df`). A round-trip run of that
patch cell on a fresh extraction of the v1.3 tree wrote all 28 files, reported
`43 passed` for `tests/test_stage11.py` + `tests/test_stage12.py`, and ran the
Stage 12 demo to completion (exit code 0); the same tree then passed
`tests/test_stage8.py` (16/16) and `tests/test_stage15.py` (7/7), and
`tests/test_stage13.py` (5/5).

**Local execution (not Kaggle):** the v1.4 modules were extracted from the
patched notebook into a temp tree and tested locally with
`python -m pytest -p no:asyncio tests -q`: **142 passed in 182.40s**. The
Stage 15 test subprocess now receives `-p no:asyncio`, so this machine's
incompatible `pytest-asyncio` plugin no longer breaks the contained lab; the
lab also kills its test process tree on timeout and reports that it is not an
OS-level sandbox. Per-suite results on the extracted tree: stages 2/3/4/6/7/8
**71 passed** in 39.45s (Stage 4 is now 11/11 after the `_short_feedback`
fix); stages 11/12 **43 passed** in 39.03s; stages 11-14 **51 passed** in
49.70s; Stage 15 **7 passed** in 62.63s. Local mock demos for Stages 11, 12
and 14 ran to completion using fresh timestamped experiment dirs under a temp
`STATE_ROOT`; the Stage 12 mock positive control reported
`behaviour_changed: False`, `reward_delta: 0.0`, `format_success_delta: 0.0`
with solver/researcher prompt hashes changed and planner unchanged (as
expected: `MockProvider` ignores genome system prompts), mock evaluation tied
at `mean_reward 1.0` / 4 of 6 passed, promotion was rejected, paired editor
advantage was 0.0, the 2-seed campaign aggregate showed no gain (sign tests
empty, `rsi_established: False`), and every claim kept `rsi_established:
False`.

**Kaggle execution so far (v1.3 and earlier; v1.4 has not yet been run there):**

| Suite / cell | Kaggle result |
|---|---|
| Base runtime (`tests/test_smoke.py`) + selftest | **13/13 passed**; Stage 2 mutation lab: 4 experiments, 2 guardrails broken in disposable forks, 0 containment failures, 6/6 live probes held, live tree intact |
| Stage 2 | **12/12 passed** |
| Stage 3 | **12/12 passed** |
| Stage 4 | **10/11 passed** in v1.3; the one failure was the `_short_feedback` `NoneType` `%d` formatting bug fixed in v1.4 (local now 11/11) |
| Stage 6 | **11/11 passed** in 0.26s; live mode skipped when disabled |
| Stage 7 + Stage 8 | **24/24 passed** (after the policy-merge test was added) |
| Stage 12 (v1.3 harness) | **8/8 old tests passed**; v1.4 replaces this with 37 Stage 11+12 tests (local) |
| Stage 13 | **4/4 passed** |
| Stage 14 | **3/3 passed** |
| Stage 15 | **5/5 passed** |

- Stage 7 + Stage 8 mock director demo on Kaggle: 3 mock epochs with
  `source=director`; the independent gate re-verified dev + locked acceptance
  (`acceptance_checked=True`, `reproducible=True`, `VALIDATED_RESULT`, no
  novelty asserted). Stage 8 triage recorded digest-bound dossier
  `DOSSIER-9303e6747970`, catalog match `batcher_odd_even`, external review
  `NOT_REQUIRED`, `next: NO_DISCOVERY_CLAIM; RESULT_VERIFIED_ONLY`, with
  `rsi_established: False`.
- Live Qwen3.5-9B (Part VI) ran on Kaggle GPU T4 x2: the model downloaded and
  loaded (exposing a retry-prompt formatting bug that was fixed). Live Part
  VII director dev improvements were `[0, 0]`. The latest live v1.3 Stage 12
  agent run scored parent `A000` **0/1** and child `A006` **0/1** (evaluation
  error) and promotion was rejected; 7 generation records were archived. The
  v1.3 Stage 12 "editor advantage 0.4" came from a deterministic synthetic
  weak/strong scoring stub, not from agent evaluation, and that block is
  removed in v1.4.
- Weight-level QLoRA (Part IX): the first adapter trained and saved at
  `STATE_ROOT/finetune/qwen_lora`; a two-prompt held-out check moved from
  `{9: False, 10: False}` to `{9: False, 10: True}` (smoke test only). The
  stricter 6-sample measurable protocol showed **0/6 -> 0/6** (rate delta
  0.0) while training loss fell 0.98 -> 0.74: fitting, not generalization.
- `rsi_established` stayed `False` in every live and mock output; no
  `NOVEL_DISCOVERY` was claimed without digest-bound independent external
  review.

**Still to collect for v1.4 on Kaggle:** Run All of the updated notebook (or a
v1.3 session plus `Stage12_v14_paste_cell.py`) on CPU mock and GPU T4 x2
live, then collect the `tests/test_stage11.py`–`tests/test_stage15.py` pytest
summaries, the Stage 12 positive-control block (with live Qwen for M1), the
generation/promotion/archive block, and the paired editor-advantage block.
Live M1, M2-M7, and any RSI claim remain open until those runs are checked.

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
