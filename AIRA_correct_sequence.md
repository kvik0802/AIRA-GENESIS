# AIRA Genesis — Correct Sequence and Current Status

Source notebook: `AIRA_Genesis_Unified_v1_3.ipynb` (169 cells, saved outputs checked 2026-12-29).

## Important distinction

- **Build order** = the order in which the notebook constructs the system (Parts I–XV).
- **Proof order** = after all stages are built, run the final comparative evaluation/proof last.
- Evaluation/proof does **not** create improvement. Improvement must come from a trained candidate, prompt/editor evolution, or another substantive change that beats the baseline under a locked evaluator.

---

## Correct build sequence

### 0. Preflight — before any live/GPU run
- Use persistent storage for `AIRA_STATE_ROOT` (Drive/dataset), not ephemeral `/content/aira_state`.
- Smoke-test the registry with known-good dev answers before spending model calls. Note on the Stage 11 `code_improvement` cap (checked): it is insertion-level (`sum(n*(n-1)/2)`); the buggy generator satisfies the size cap but fails exhaustive verification, and a repaired insertion passes exactly at cap. Efficiency > 1.0 requires a sub-insertion/Batcher-level generator.
- Smoke-test the registry with known-good dev answers before spending model calls.
- Freeze baseline/promoted policy, evaluator, seeds, splits, and budgets.

### Part I — Stage 0 + Stage 1: Root of trust + core runtime
- Permission registry, audit log, kill switch, persistent state, task state machine, mock/transformers provider abstraction.
- Saved result: smoke tests **13 passed**; selftest **13 passed, 0 failed**.
- Status: engineering foundation works; mock only.

### Part II — Stage 2: Cognitive engine + evaluation + guardrails
- Evidence/cognitive pipeline, deterministic evaluation, promotion policy, mutation lab probes.
- Saved result: **12 passed**; live probes **6/6 held**; live tree intact.
- Status: guardrail/containment mechanics demonstrated in forks.

### Part III — Stage 3: Discovery engine
- Sorting-network oracle, sandbox, hypothesis contract, deterministic search, SDM, novelty gate.
- Saved result: **12 passed**.
- Finding: mock insertion generator verified for n=4..14 but worse than Batcher/best-known; evolutionary search only matched Batcher at n=9.
- Status: correctness verification works; **no novelty/discovery**.

### Part IV — Stage 4: AlphaEvolve-style engine + RAGen genomes
- Program DB/islands, executable genomes, evaluator cascade, miniature meta-RSI demo.
- Saved result: **11 passed**.
- Finding: best program was the Batcher seed; meta-loop improvement **False**.
- Status: search infrastructure works; **no improvement over Batcher**.

### Part V — Stage 6 (+ Stage 9 weight-meta-controller experiment inside this part)
- Closed-loop meta controller with locked evaluator; learned surrogate weights.
- Saved result: **11 passed**.
- Finding: improvements `[0,0,0,0,0,0]`; held-out delta_size=0 on seeds 7 and 13; `rsi_established: False`.
- Status: controller mechanics shown; **no RSI/compounding established**.

### Part VI — Legacy live Qwen section
- Disabled/skipped by design. Do not use for the TwIL-8B track.

### Part VII — Stage 7 + Stage 8: Autonomous director + triage
- Director loop, discovery analysis/catalog/dossier/prior-art/triage.
- Saved result: **25 passed**.
- Finding: dev improvements `[0,0]`; best remained Batcher seed (`EVO-00001`).
- Status: autonomous loop exercised; **no dev improvement**.

### Part IX/X — Full-weight TwIL-8B reasoning experiment
- Preflight on A100-SXM4-80GB; full-parameter/GRPO-style candidate training; independent verifiers.
- Saved result/graphs: promoted **0.343** flat; candidate **0.005 → 0.185**; validation flat ~0.28; GRPO verified rollouts **0.63 → 0.00**; hidden diff **0.00**; `rsi_established: False`.
- Status: heaviest training run completed, but candidate **not promoted**; rollout collapse must be diagnosed before more generations.
- **Ordering note (checked):** in the notebook *file* order this sits before Part XI, but for an RSI attempt run it **after Part XIV**, not merely after Part XIII. Part XIII is a CPU miniature (self-edit policy + training-algorithm lab, candidate rejected) and feeds nothing into Part X; Part XIV is the first track that can produce a real positive self-edit + editor LoRA SFT. Part X code only depends on `rsi_reasoning_ext`, so moving it later is a strategy choice, not a dependency break. Gate: run Part X after Stage 12 campaign/Stage 14 shows at least one accepted positive edit; otherwise treat Part X as a separate SFT-only weight pilot.

### Part XI — Stage 11: Agent task suite + genome/runtime
- 15 pilot tasks: dev 6, validation 6, hidden 3.
- Saved result: tests/demo ran; mock baseline passed only the 3 algorithmic dev tasks; CODE/RES mock errors recorded.
- Status: evaluator/runner/genome plumbing works; CODE cap is insertion-level (buggy source fails verification; repaired insertion passes at cap).

### Part XII — Stage 12: Live editor/evaluator/generation loop
- Live TwIL-8B preflight passed; positive control: hand-written prompt edits improved reward **0.6667 → 1.0**, correct_delta=2.
- Generation loop finding: child reward **0.0**, accepted=False, editor_evolved=False; generation 1 discarded because proposal did not change a mutable file.
- Status: prompt sensitivity proven; **agent generation loop did not improve**.

### Part XIII — Stage 13: Self-edit policy + training-algorithm lab
- Saved result: **5 passed**.
- Finding: candidate algorithm held-out MSE 0.012357 vs baseline 0.012337; accepted=False (“no held-out improvement”).
- Status: outer-loop measurement works; **no accepted improvement**.

### Part XIV — Stage 14: ReST-EM outer loop + forgetting tracker
- Saved result: **6 passed**.
- Finding: all 4 live-editor attempts failed validation (no-op/invalid config); sft examples=0; trained=False; forgetting=False only because scores stayed 0.
- Status: scaffold works; **no positive edits survived, no SFT occurred**.

### Part XV — Stage 15: Contained self-modification lab
- Saved result: **7 passed**.
- Finding: comment-only patch accepted **in fork only** (returncode=0, contained=True); protected path blocked; merge requires explicit `MERGE_REVIEWED_FORK`.
- Status: containment/governance proven; **live tree unchanged, nothing merged, no capability change**.
- **Ordering note (checked):** Part XV *is* Stage 15 (same part/step). Its demo only needs Part XIII's `training/self_edit_policy.py` + `tests/test_stage13.py` to exist, so technically it can run any time after Part XIII. Recommended presentation order is still after Part X and before the final hidden/gate check; moving it before Part X is harmless but does not affect Part X training (nothing is merged).

---

## Correct rerun/proof order from here

1. **Persist state** and copy/save all prior metrics/dashboards/hashes if available.
2. **Fix evaluator trust issues**: CODE cap, output-format extraction, task registry smoke tests with known-good answers.
3. **Freeze baseline**: promoted model + prompts/genome + evaluator + seeds + splits.
4. **Baseline evaluation**: dev for diagnosis, validation for selection. Do not tune on hidden.
5. **Diagnose Part X collapse**: sample outputs, parse/format failure rate, reward/KL/LR, truncation, verifier errors for generation 2.
6. **One conservative pilot generation** (lower LR / stronger replay-KL as appropriate). Stop if verified rollout fraction stays near 0 or candidate < promoted.
7. **Separate candidate evaluation**: same tasks/seeds/temp as baseline; inspect per-family reward, format success, efficiency, regressions.
8. **Promote only if** candidate beats baseline on validation without protected-metric regressions.
9. **Stage 12/14 loops only with real positive edits**: editor must change mutable files validly and produce validation gain before any SFT/promotion.
10. **Stage 15 only for substantive patches**: fork-test real behavior-changing patches; human merges explicitly after review. Comment-only patches prove containment, not improvement.
11. **Final proof last**: regenerate Part X-style graphs + `aggregate_metrics.json` + per-task details + hashes for baseline vs final candidate. Use hidden only once, untouched, for final reporting.
12. **Claim rule**: say “improvement achieved” only if final candidate > baseline on validation and hidden/final proof, with no format-collapse/regression explanation needed. Otherwise keep `rsi_established: False`.

## RSI achievement gate — what must actually happen

`rsi_established` is hard-coded `False` in the notebook reports. Do not flip it by hand.
It should become `True` only under an explicit pilot gate, for example all of:

1. **M1 channel:** live positive control changes behavior/reward (already observed: 0.6667 -> 1.0).
2. **Real self-edits:** the model editor (not hand-written edits) produces valid, non-no-op changes.
3. **Validation promotions:** at least 2 accepted generations per seed with `reward_gain > 0`, zero regressions, budgets respected.
4. **Editor evolution:** at least one accepted child changes `prompts/editor.md` (hash differs).
5. **Editor advantage:** paired parent-vs-child editor CI excludes 0 (`low > 0`) and sign test `p <= 0.05`, replicated across seeds/targets.
6. **Compounding:** at least 6 generations so successive-delta sign test can reach `p <= 0.05`; gains tend to increase (`COMPOUNDING_SIGNAL`).
7. **Replication:** at least 3 independent seeds (`42,43,44`) with positive mean gain in most seeds.
8. **Final hidden proof:** untouched hidden baseline-vs-final candidate is positive after all selection is frozen.
9. **No collapse artifacts:** format success and per-family validation do not collapse; for Part X, GRPO rollouts must not go to 0.

### Why the previous runs failed (code-level)

- **Stage 12 loop was blind:** `recursive_loop.run_generations` asks the editor before evaluating the parent on the loop tasks, and `build_edit_prompt` only receives archive summaries. The editor never sees the parent's per-task checker failures for `RES-002`.
- **Editor temperature was solver temperature:** `generate_editor` defaults to `agent_config.json` temperature `0.0`, so retries are near-deterministic. Proposal sampling needs a separate editor temperature (e.g. 0.7) while solver evaluation stays at 0.0.
- **Loop task set too sparse:** live loop was bounded to `RES-002` only, parent reward 0.0 -> child 0.0. One hard research task gives almost no gradient. Use several validation tasks for selection and dev failures for diagnosis.
- **Trivial edit selected:** generation 0 changed only `agent_config.json` (80 -> 83 chars), did not evolve the editor, and produced no reward gain. Steer the editor to family prompts (`solver.md`, `researcher.md`, `planner.md`) tied to observed failures; note the runtime repair lever `max_steps` in [1,3] is legitimate but must be diagnosed, not random.
- **Stage 14 had no feedback loop:** all samples used the same prompt; invalid/no-op applies were printed but not fed back as the next sample's constraint. Feed the last `SelfEditorError` into the next sample prompt, state config bounds exactly (`temperature` [0,2], `max_new_tokens` [16,2048], `max_steps` [1,3]), and require complete `REPLACE_FILE` JSON for `agent_config.json`.
- **Part X GRPO destabilized the candidate:** generation 1 sampled rollouts were 0.63 correct before the GRPO update, then the candidate policy score fell to 0.005. GRPO uses `beta=0` (no KL), the same LR as SFT, 2 epochs, group 4 / tasks 2 / 128 tokens in the quick profile. Disable GRPO for the first SFT-only pilot, or add a separate much smaller GRPO LR scale, 1 epoch, larger group/tasks/tokens, and a KL/reference penalty.
- **Part X arm exploration forced a worse arm:** with 2 generations, the UCB code picks the first unused arm each generation, so generation 2 was forced to Medium LR / half replay regardless of generation 1. Run more generations, or restrict arms to Low LR/full replay for a stability pilot.
- **Part X quick profile was too small:** 1 seed, 2 generations, warmup 64, GRPO tokens 128. That cannot meet the compounding/replication gate above.

### Recommended RSI run order from here

1. Patch Stage 12: evaluate parent first, pass per-task failure records to the editor, separate editor temperature, widen loop tasks, raise editor retries to 5.
2. Run a short Stage 12 pilot: 1 seed, 6 generations, validation tasks `ALG-004,ALG-006,RES-002,RES-004`. Stop if no accepted generation or editor never evolves.
3. If pilot promotes, run campaign seeds `42,43,44`, generations 6-8, then paired editor advantage with enough targets/attempts for a CI.
4. Run Stage 14 only after at least one positive self-edit exists; feed apply errors back into sampling.
5. For Part X, first run SFT-only (`AIRA_ENABLE_GRPO=0`), Low LR/full replay, generations >= 6, seeds `42,43,44` if compute allows. Add GRPO back only as an ablation after an SFT candidate is promoted.
6. Freeze the winner, run final hidden proof once, and only then consider an evidence-gated `rsi_established: True` under the pilot definition above.

## RSI patched copy ready (2026-12-29)

- Original untouched: `C:\Users\vicky\Downloads\AIRA_Genesis_Unified_v1_3.ipynb`
- File to run (all changes applied in place, no separate notebook): `C:\Users\vicky\AIRA-GENESIS\AIRA_Genesis_Unified_v1.3.ipynb` (172 cells; includes an inserted persistent-state/Drive setup cell before the session cell and an inserted Stage 12 pilot-env cell before the Stage 12 demo). This copy uses the gated Part X launch variant, so Part X stability defaults live in the profile cell.
- Patch script (re-runnable, asserts every replacement): `C:\Users\vicky\Downloads\patch_rsi_notebook.py`
- Materializer for local tests: `C:\Users\vicky\Downloads\materialize_patched.py`
- Local verification on the patched copy: all patched writefile cells compile; campaign gate false-without-evidence / true-only-with-complete-fabricated-evidence checks pass; ReST-EM feedback check passes (second prompt contains the apply failure); Stage 12+14 tests **46 passed, 1 deselected** on the in-place Unified file materialized locally (tiny-LoRA test excluded locally); implementation audit in `scripts/audit_rsi_impl.py` passes all checks.
- What changed: Stage 12 evaluates the parent first and passes checker diagnosis records to the editor; editor proposal temperature is separate (`AIRA_RSI_EDITOR_TEMPERATURE`, default 0.7) while solver config stays temp 0; loop tasks widened to `ALG-004,ALG-006,RES-002,RES-004`; Stage 14 feeds apply/no-gain failures into the next sample prompt; Part X has `AIRA_GRPO_LR_SCALE` + `AIRA_RSI_ARM_MODE=low`, quick profile is SFT-only 6-generation seed-42 pilot; campaign and Part X `rsi_established` now come from strict evidence gates (still False unless every criterion passes). Round-2 blocker fixes: per-family diagnosis hints in the editor prompt, `agent_config.json` JSON extraction (values still runtime-validated, no clamping), Stage 14 apply errors propagate into the next-sample feedback, Part X sorting targets encoded as `{"comparators": [[i,j]]}` (previously discarded by the verifier), and Part X is opt-in by default (`AIRA_FINETUNE=0`) so Run-All reaches the agent track first.
- Run order on GPU: set persistent `AIRA_STATE_ROOT` -> Parts I-IX (skip the Part X launch cell on the first pass) -> Part XI Stage 11 -> Stage 12 pilot (6 generations, watch for first **accepted** generation + `editor_evolved=True`) -> campaign 42,43,44 x 6-8 -> paired editor advantage -> Stage 13 (cheap, anytime) -> Stage 14 -> **Part IX/X last among training tracks** (run writefile cells for `rsi_reasoning_ext`/`rsi_full_experiment`, then the launch cell; SFT-only pilot -> seeds 42,43,44 for the Part X gate) -> Stage 15 containment demo -> hidden final proof once, last.

## Bottom line from saved notebook outputs

Achieved: full harness/codebase, tests, deterministic evaluation, contained mutation governance, live TwIL loading, positive-control prompt sensitivity, and completed demos/experiments.

Not achieved: established RSI, promoted candidate improvement, novel sorting network beating Batcher/best-known, accepted agent-loop evolution, ReST-EM SFT from positive edits, or any merged self-modification.
