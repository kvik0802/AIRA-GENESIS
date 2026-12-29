"""Create an RSI-patched copy of AIRA_Genesis_Unified_v1_3.ipynb.

Patches (evidence-enabling, not proof by itself):
- Stage 12: evaluate parent before editing and pass checker diagnosis records
  to the self-editor; separate editor proposal temperature from solver temp.
- Stage 14: feed apply/no-gain feedback into the next ReST-EM sample prompt.
- Campaign/Part X: strict evidence gates for rsi_established (remain False
  unless every criterion passes).
- Part X: safer GRPO LR scale + optional low-LR arm mode; quick profile set
  to an SFT-only 6-generation pilot.
Copy mode leaves the source untouched; in-place mode patches the target file directly.
"""
import ast
import json
import os
import sys

# Usage:
#   python patch_rsi_notebook.py                  # Downloads copy -> patched copy
#   python patch_rsi_notebook.py SRC DST          # explicit source/destination
#   python patch_rsi_notebook.py TARGET           # in-place patch of TARGET
if len(sys.argv) >= 3:
    SRC, DST = sys.argv[1], sys.argv[2]
elif len(sys.argv) == 2:
    SRC = DST = sys.argv[1]
else:
    SRC = r"C:\Users\vicky\Downloads\AIRA_Genesis_Unified_v1_3.ipynb"
    DST = r"C:\Users\vicky\Downloads\AIRA_Genesis_RSI_patched.ipynb"
PATCHED_IDS = set()

with open(SRC, encoding="utf-8") as f:
    nb = json.load(f)


def cell_text(cell):
    src = cell.get("source", [])
    return "".join(src) if isinstance(src, list) else str(src)


def set_text(cell, text):
    cell["source"] = text.splitlines(True)


def find_writefile(name):
    prefix = "%%writefile " + name
    hits = []
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        if cell_text(cell).startswith(prefix):
            hits.append(i)
    if len(hits) != 1:
        raise SystemExit("%s: expected 1 writefile cell, got %s" % (name, hits))
    return hits[0]


def find_containing(snippet):
    hits = []
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code" and snippet in cell_text(cell):
            hits.append(i)
    if len(hits) != 1:
        raise SystemExit("snippet %r: expected 1 cell, got %s" % (snippet[:60], hits))
    return hits[0]


def replace_in_cell(idx, old, new, label):
    cell = nb["cells"][idx]
    text = cell_text(cell)
    count = text.count(old)
    if count != 1:
        raise SystemExit("%s: expected 1 occurrence in cell %d, got %d" % (label, idx, count))
    set_text(cell, text.replace(old, new, 1))
    PATCHED_IDS.add(id(cell))
    print("patched %-28s cell %d" % (label, idx))


# ---------------------------------------------------------------------------
# agents/self_editor.py: build_edit_prompt gains diagnosis records + constraints
# ---------------------------------------------------------------------------
idx = find_writefile("agents/self_editor.py")
replace_in_cell(
    idx,
    "def build_edit_prompt(agent, history=None, limit=5, content_limit=800):",
    "def build_edit_prompt(agent, history=None, limit=5, content_limit=800, diagnosis=None):",
    "self_editor signature",
)

old_recent = r"    recent = [str(item)[:300] for item in (history or [])[-limit:]]"
new_recent = old_recent + "\n" + r'''    diagnosis_lines = []
    for record in (diagnosis or [])[-12:]:
        if isinstance(record, dict):
            detail = json.dumps(record.get('detail') or {}, sort_keys=True)[:900]
            diagnosis_lines.append(
                'task=%s family=%s reward=%s passed=%s functional=%s efficiency=%s status=%s detail=%s' % (
                    record.get('task_id'), record.get('task_family'),
                    record.get('reward'), record.get('passed'),
                    record.get('functional_score'),
                    record.get('efficiency_score'), record.get('status'),
                    detail))
        else:
            diagnosis_lines.append(str(record)[:1200])'''
replace_in_cell(idx, old_recent, new_recent, "self_editor diagnosis lines")

replace_in_cell(
    idx,
    r"""        'Recent experiment history: %s\n'
        'Current mutable file contents:\n%s\n'""",
    r"""        'Recent experiment history: %s\n'
        'Parent evaluation diagnosis (deterministic checker records; target these failures):\n%s\n'
        'Current mutable file contents:\n%s\n'""",
    "self_editor diagnosis section",
)

replace_in_cell(
    idx,
    r"json.dumps(recent), '\n'.join(contents), MAX_FILES,",
    r"json.dumps(recent), '\n'.join(diagnosis_lines) or '(none supplied)', '\n'.join(contents), MAX_FILES,",
    "self_editor diagnosis arg",
)

old_constraints = r"'are accepted. Valid file names: %s.\n'"
new_constraints = old_constraints + "\n        " + r"""'Constraints: the replacement must actually differ from the current file (no no-op edits). Prefer editing the prompt file for the failing task family shown in the diagnosis. Edit agent_config.json only when the diagnosis is about repair steps, token budget, or output length; if you replace it, send a complete JSON object with temperature in [0,2], max_new_tokens in [16,2048], and max_steps in [1,3].\n'"""
replace_in_cell(idx, old_constraints, new_constraints, "self_editor constraints")

# ---------------------------------------------------------------------------
# rsi/recursive_loop.py: evaluate parent first, pass diagnosis, editor temp
# ---------------------------------------------------------------------------
idx = find_writefile("rsi/recursive_loop.py")

# Remove the later parent evaluation first (parent_result is reused from pre-eval).
replace_in_cell(
    idx,
    r"""        parent_result = agent_evaluator.evaluate_agent(
            parent, provider, task_ids=task_ids, split=split,
            token_budget=token_budget)
        child_result = agent_evaluator.evaluate_agent(""",
    r"""        child_result = agent_evaluator.evaluate_agent(""",
    "recursive_loop reuse parent_result",
)

replace_in_cell(
    idx,
    "    return max(1, min(5, value))",
    "    return max(1, min(5, value))\n\n\n"
    + r'''def editor_temperature(default=0.7):
    ''' + "'''Proposal-sampling temperature, separate from solver config temperature.'''" + r'''
    raw = os.environ.get('AIRA_RSI_EDITOR_TEMPERATURE', '')
    try:
        value = float(raw) if str(raw).strip() else float(default)
    except ValueError:
        value = float(default)
    return max(0.0, min(1.5, value))''',
    "recursive_loop editor_temperature",
)

replace_in_cell(
    idx,
    "        parent_snapshot = agent_runtime.harness_snapshot(parent)",
    "        parent_snapshot = agent_runtime.harness_snapshot(parent)\n"
    + r'''        # Evaluate the parent first so the editor sees deterministic checker
        # failures instead of editing blind. The result is reused below for
        # the promotion decision, so the parent is not evaluated twice.
        parent_result = agent_evaluator.evaluate_agent(
            parent, provider, task_ids=task_ids, split=split,
            token_budget=token_budget)
        parent_diagnosis = parent_result.get('records') or []''',
    "recursive_loop parent pre-eval",
)

replace_in_cell(
    idx,
    "            prompt = self_editor.build_edit_prompt(parent, archive.generations())",
    r"""            try:
                prompt = self_editor.build_edit_prompt(
                    parent, archive.generations(), diagnosis=parent_diagnosis)
            except TypeError:
                # Older/monkeypatched build_edit_prompt signatures stay usable.
                prompt = self_editor.build_edit_prompt(parent, archive.generations())""",
    "recursive_loop prompt diagnosis",
)

replace_in_cell(
    idx,
    r"""                raw, _meta = agent_runtime.generate_editor(
                    parent, editor_provider, prompt)""",
    r"""                raw, _meta = agent_runtime.generate_editor(
                    parent, editor_provider, prompt,
                    temperature=editor_temperature())""",
    "recursive_loop editor temp call",
)

replace_in_cell(
    idx,
    "                'tokens': editor_tokens}, 'error': edit_error})",
    r"""                'parent_tokens': int(
                    parent_result['summary'].get('total_token_cost') or 0),
                'tokens': editor_tokens + int(
                    parent_result['summary'].get('total_token_cost') or 0)}, 'error': edit_error})""",
    "recursive_loop discarded tokens",
)

# ---------------------------------------------------------------------------
# rsi/editor_advantage.py: editor proposal temperature
# ---------------------------------------------------------------------------
idx = find_writefile("rsi/editor_advantage.py")
replace_in_cell(
    idx,
    "CLAIM = 'PAIRED_EDITOR_ADVANTAGE_ONLY'",
    "CLAIM = 'PAIRED_EDITOR_ADVANTAGE_ONLY'\n\n\n"
    + r'''def editor_temperature(default=0.7):
    ''' + "'''Proposal-sampling temperature, separate from solver config temperature.'''" + r'''
    raw = os.environ.get('AIRA_RSI_EDITOR_TEMPERATURE', '')
    try:
        value = float(raw) if str(raw).strip() else float(default)
    except ValueError:
        value = float(default)
    return max(0.0, min(1.5, value))''',
    "editor_advantage editor_temperature",
)
replace_in_cell(
    idx,
    r"""            raw, _meta = agent_runtime.generate_editor(
                editor_agent, provider, prompt)""",
    r"""            raw, _meta = agent_runtime.generate_editor(
                editor_agent, provider, prompt,
                temperature=editor_temperature())""",
    "editor_advantage editor temp call",
)

# ---------------------------------------------------------------------------
# training/rest_em.py: feed apply/no-gain feedback into the next sample
# ---------------------------------------------------------------------------
idx = find_writefile("training/rest_em.py")
replace_in_cell(
    idx,
    r"""    before = float(evaluate_fn(base_agent))
    records = []""",
    r"""    before = float(evaluate_fn(base_agent))
    records = []
    current_prompt = prompt""",
    "rest_em current_prompt",
)
replace_in_cell(
    idx,
    "        completion = sample_fn(provider, prompt, index)",
    "        completion = sample_fn(provider, current_prompt, index)",
    "rest_em sample prompt",
)
replace_in_cell(
    idx,
    r"""        try:
            child = apply_fn(base_agent, completion, index)
        except Exception:
            child = None""",
    r"""        completion_error = ''
        try:
            child = apply_fn(base_agent, completion, index)
        except Exception as exc:  # apply_fn may raise instead of returning None
            child = None
            completion_error = '%s: %s' % (type(exc).__name__, str(exc)[:300])""",
    "rest_em apply error capture",
)
replace_in_cell(
    idx,
    r'''        records.append({
            'prompt': prompt, 'completion': completion,
            'score_before': before, 'score_after': after,
            'reward': binary_reward(before, after) if child is not None else 0,
            'child_id': getattr(child, 'version_id', None),
        })
    examples = build_sft_examples(records)''',
    r'''        records.append({
            'prompt': current_prompt, 'completion': completion,
            'score_before': before, 'score_after': after,
            'reward': binary_reward(before, after) if child is not None else 0,
            'child_id': getattr(child, 'version_id', None),
        })
        # Feedback for the next sample: an invalid/no-op edit or an edit with
        # no validation gain must change the next prompt, not repeat blindly.
        if child is None:
            current_prompt = (
                prompt + '\n\nPrevious sample ' + str(index) +
                ' failed to apply' +
                ((' (' + completion_error + ')') if completion_error else '') +
                '. Do not repeat that proposal. Return one JSON object with a '
                'REPLACE_FILE modification containing complete new contents for '
                'a mutable prompt file. Valid mutable files: prompts/planner.md, '
                'prompts/solver.md, prompts/researcher.md, prompts/editor.md, '
                'agent_config.json. If you edit agent_config.json, send a complete '
                'JSON object with temperature in [0,2], max_new_tokens in '
                '[16,2048], and max_steps in [1,3]. Previous completion: ' +
                str(completion)[:1500])
        elif records[-1]['reward'] == 0:
            current_prompt = (
                prompt + '\n\nPrevious sample ' + str(index) +
                ' applied but gave no validation gain (before=' +
                str(before) + ', after=' + str(after) +
                '). Diagnose a different weakness from the parent evaluation '
                'records and target a different failing family or edit '
                'strategy. Previous completion: ' +
                str(completion)[:1500])
    examples = build_sft_examples(records)''',
    "rest_em feedback prompt",
)

# ---------------------------------------------------------------------------
# rsi/campaign.py: strict pilot evidence gate (still False unless all pass)
# ---------------------------------------------------------------------------
idx = find_writefile("rsi/campaign.py")
gate_code = r'''
def pilot_rsi_gate(aggregate, seed_records=None):
    """Strict evidence gate for a pilot RSI claim.

    `rsi_established` is set only when every criterion below passes across
    independent seeds. The per-seed `aggregate_seeds` summary still reports
    False; this gate is applied once at the end of `run_campaign`.
    """
    aggregate = aggregate or {}
    seed_records = list(seed_records or [])
    summaries = [(record or {}).get('summary') or {} for record in seed_records]
    compounding_ready = 0
    hidden_positive = 0
    for record, summary in zip(seed_records, summaries):
        if ((summary.get('compounding') or {}).get('status')
                == 'COMPOUNDING_SIGNAL'):
            compounding_ready += 1
        hidden = (record or {}).get('hidden_replication') or {}
        hidden_summary = hidden.get('summary') or {}
        if (hidden.get('candidate_was_promoted')
                and float(hidden_summary.get('mean') or 0.0) > 0):
            hidden_positive += 1
    editor_ci = aggregate.get('editor_advantage_ci') or {}
    reward_sign = aggregate.get('reward_gain_sign_test') or {}
    editor_sign = aggregate.get('editor_advantage_sign_test') or {}
    reasons = []
    if int(aggregate.get('seeds') or 0) < 3:
        reasons.append('need at least 3 independent seeds')
    if int(aggregate.get('accepted') or 0) < 6:
        reasons.append('need at least 6 accepted generations')
    if int(aggregate.get('seeds_with_positive_gain') or 0) < 2:
        reasons.append('need positive mean gain in at least 2 seeds')
    if not (editor_ci.get('low') is not None and editor_ci.get('low') > 0):
        reasons.append('editor advantage CI low must be > 0')
    if int(aggregate.get('seeds_with_positive_editor_advantage') or 0) < 2:
        reasons.append('need positive editor advantage in at least 2 seeds')
    if not reward_sign.get('significant'):
        reasons.append('reward-gain sign test must be significant')
    if not editor_sign.get('significant'):
        reasons.append('editor-advantage sign test must be significant')
    if compounding_ready < 2:
        reasons.append('need COMPOUNDING_SIGNAL in at least 2 seeds')
    if hidden_positive < 2:
        reasons.append('need positive promoted hidden replication in at least 2 seeds')
    established = not reasons
    return {
        'established': established,
        'rsi_established': established,
        'claim': 'PILOT_RSI_EVIDENCE_GATE_ONLY',
        'reasons': reasons,
        'criteria': {
            'seeds': aggregate.get('seeds'),
            'accepted': aggregate.get('accepted'),
            'seeds_with_positive_gain': aggregate.get('seeds_with_positive_gain'),
            'seeds_with_positive_editor_advantage': aggregate.get(
                'seeds_with_positive_editor_advantage'),
            'editor_advantage_ci': editor_ci,
            'reward_gain_sign_test': reward_sign,
            'editor_advantage_sign_test': editor_sign,
            'compounding_ready_seeds': compounding_ready,
            'hidden_positive_seeds': hidden_positive,
        },
    }


'''
replace_in_cell(
    idx,
    "def campaign_report(result):",
    gate_code + "def campaign_report(result):",
    "campaign pilot_rsi_gate",
)
replace_in_cell(
    idx,
    r'''    aggregate = aggregate_seeds(
        [state['seeds'].get(str(seed)) or {} for seed in seed_list])
    state['aggregate'] = aggregate
    _save_state(state_path, state)
    result = {
        'campaign_root': campaign_root,
        'state_path': state_path,
        'seeds': [state['seeds'].get(str(seed)) for seed in seed_list],
        'aggregate': aggregate,
        'claim': CAMPAIGN_CLAIM,
        'rsi_established': False,
    }''',
    r'''    aggregate = aggregate_seeds(
        [state['seeds'].get(str(seed)) or {} for seed in seed_list])
    gate = pilot_rsi_gate(
        aggregate, [state['seeds'].get(str(seed)) or {} for seed in seed_list])
    aggregate['rsi_established'] = bool(gate['established'])
    aggregate['pilot_rsi_gate'] = gate
    state['aggregate'] = aggregate
    _save_state(state_path, state)
    result = {
        'campaign_root': campaign_root,
        'state_path': state_path,
        'seeds': [state['seeds'].get(str(seed)) for seed in seed_list],
        'aggregate': aggregate,
        'claim': CAMPAIGN_CLAIM,
        'rsi_established': bool(gate['established']),
        'pilot_rsi_gate': gate,
    }''',
    "campaign gate wiring",
)
replace_in_cell(
    idx,
    r'''        '',
        'A significant sign test over a tiny task suite is a signal at most.',
        'Hidden replication is final-only and never feeds promotion. A signal',
        'on this small pilot suite is not evidence of recursive '
        'self-improvement; the rsi_established flag stays False.',
    ]
    return '\n'.join(lines)''',
    r'''        '',
        'A significant sign test over a tiny task suite is a signal at most.',
    ]
    gate = aggregate.get('pilot_rsi_gate') or {}
    if gate.get('established') or aggregate.get('rsi_established'):
        lines.append(
            'Pilot RSI gate established under the pilot definition; this result '
            'is not evidence of recursive self-improvement in general.')
    else:
        lines.append(
            'Hidden replication is final-only and never feeds promotion. A signal '
            'on this small pilot suite is not evidence of recursive '
            'self-improvement; the rsi_established flag stays False.')
    return '\n'.join(lines)''',
    "campaign report gate text",
)

# ---------------------------------------------------------------------------
# rsi_full_experiment.py: GRPO LR scale, low arm mode, launch evidence gate
# ---------------------------------------------------------------------------
idx = find_writefile("rsi_full_experiment.py")
replace_in_cell(
    idx,
    "    grpo_clip = 0.2",
    "    grpo_clip = 0.2\n"
    "    grpo_lr_scale = float(os.environ.get('AIRA_GRPO_LR_SCALE', '0.1'))",
    "partx grpo_lr_scale",
)
replace_in_cell(
    idx,
    r"""    if not (2 <= grpo_group_size <= 8 and 1 <= grpo_epochs <= 3 and
            1 <= grpo_task_count <= 8 and 16 <= grpo_max_tokens <= 256):
        raise ValueError('Invalid GRPO settings. Group 2-8, epochs 1-3, tasks 1-8, tokens 16-256.')""",
    r"""    if not (2 <= grpo_group_size <= 8 and 1 <= grpo_epochs <= 3 and
            1 <= grpo_task_count <= 8 and 16 <= grpo_max_tokens <= 256
            and 0 < grpo_lr_scale <= 1):
        raise ValueError('Invalid GRPO settings. Group 2-8, epochs 1-3, tasks 1-8, tokens 16-256, LR scale (0,1].')""",
    "partx grpo_lr_scale validation",
)
replace_in_cell(
    idx,
    "'clip': grpo_clip, 'beta': 0.0",
    "'clip': grpo_clip, 'lr_scale': grpo_lr_scale, 'beta': 0.0",
    "partx signature grpo lr_scale",
)
replace_in_cell(
    idx,
    "'optimizer': optimizer, 'generations': generations,",
    "'optimizer': optimizer, 'arm_mode': os.environ.get('AIRA_RSI_ARM_MODE', 'explore').lower(), 'generations': generations,",
    "partx signature arm_mode",
)
replace_in_cell(
    idx,
    "    arms = [(1e-6, 1.0), (2.5e-6, 0.5), (5e-6, 0.25)]",
    r"""    arm_mode = os.environ.get('AIRA_RSI_ARM_MODE', 'explore').lower()
    arms = ([(1e-6, 1.0)] * 3 if arm_mode == 'low'
            else [(1e-6, 1.0), (2.5e-6, 0.5), (5e-6, 0.25)])""",
    "partx low arm mode",
)
replace_in_cell(
    idx,
    "            grpo_report = grpo_update(rl_tasks, lr, run_seed * 10000 + generation + 500000)",
    "            grpo_report = grpo_update(rl_tasks, lr * grpo_lr_scale, run_seed * 10000 + generation + 500000)",
    "partx grpo lr scale call",
)
replace_in_cell(
    idx,
    "    summary = {'seeds': seeds, 'runs': reports, 'rsi_established': False,",
    r"""    hidden_ci = confidence_interval([r['hidden_gain'] for r in reports])
    baseline_ci = confidence_interval(
        [r['advantage_over_baseline'] for r in reports])
    gate_reasons = []
    if len(seeds) < 3:
        gate_reasons.append('need at least 3 independent seeds')
    if not all(r.get('hidden_gain', 0) > 0 for r in reports):
        gate_reasons.append('every seed hidden_gain must be positive')
    if not (hidden_ci.get('low') is not None and hidden_ci.get('low') > 0):
        gate_reasons.append('hidden_gain_ci low must be > 0')
    if not (baseline_ci.get('low') is not None and baseline_ci.get('low') > 0):
        gate_reasons.append('advantage_over_baseline_ci low must be > 0')
    measured_ready = sum(
        1 for r in reports
        if int(r.get('measured_meta_generations') or 0) >= 3
        and float(r.get('meta_advantage_trend_slope') or 0.0) > 0)
    if measured_ready < 2:
        gate_reasons.append(
            'need at least 2 seeds with >=3 measured meta generations and positive slope')
    pilot_gate = {
        'established': not gate_reasons,
        'rsi_established': not gate_reasons,
        'claim': 'PILOT_RSI_EVIDENCE_GATE_ONLY',
        'reasons': gate_reasons,
        'measured_ready_seeds': measured_ready,
        'hidden_gain_ci': hidden_ci,
        'advantage_over_baseline_ci': baseline_ci,
    }
    summary = {'seeds': seeds, 'runs': reports, 'rsi_established': bool(pilot_gate['established']), 'pilot_rsi_gate': pilot_gate,""",
    "partx launch pilot gate",
)

# ---------------------------------------------------------------------------
# Notebook profile cells: RSI-friendly defaults for the patched copy
# ---------------------------------------------------------------------------
idx = find_containing('os.environ.setdefault("AIRA_RSI_EDITOR_RETRIES", "3")')
replace_in_cell(
    idx,
    'os.environ.setdefault("AIRA_RSI_EDITOR_RETRIES", "3")',
    'os.environ.setdefault("AIRA_RSI_EDITOR_RETRIES", "5")\n'
    'os.environ.setdefault("AIRA_RSI_EDITOR_TEMPERATURE", "0.7")',
    "profile editor retries/temp",
)
replace_in_cell(
    idx,
    'os.environ.setdefault("AIRA_RSI_PAIRED_EDIT_RETRIES", "2")',
    'os.environ.setdefault("AIRA_RSI_PAIRED_EDIT_RETRIES", "3")',
    "profile paired retries",
)
replace_in_cell(
    idx,
    'os.environ.setdefault("AIRA_RSI_CAMPAIGN_SEEDS", "42,43")',
    'os.environ.setdefault("AIRA_RSI_CAMPAIGN_SEEDS", "42,43,44")\n'
    'os.environ.setdefault("AIRA_RSI_TASKS", "ALG-004,ALG-006,RES-002,RES-004")\n'
    'os.environ.setdefault("AIRA_RSI_EDITOR_ATTEMPTS", "3")\n'
    'os.environ.setdefault("AIRA_RSI_ARM_MODE", "low")\n'
    'os.environ.setdefault("AIRA_GRPO_LR_SCALE", "0.1")',
    "profile campaign tasks/seeds",
)
replace_in_cell(
    idx,
    'os.environ.setdefault("AIRA_RESTEM_SAMPLES", "4")',
    'os.environ.setdefault("AIRA_RESTEM_SAMPLES", "8")',
    "profile restem samples",
)
# Part X stability defaults in the profile cell. The gated Part X launch
# variant (no quick-profile overrides) reads these env values directly;
# the quick-profile variant overrides them again with the same values.
for _old, _new, _label in [
    ('os.environ.setdefault("AIRA_FINETUNE", "1")',
     'os.environ.setdefault("AIRA_FINETUNE", "0")', "profile partx opt-in"),
    ('os.environ.setdefault("AIRA_ENABLE_GRPO", "1")',
     'os.environ.setdefault("AIRA_ENABLE_GRPO", "0")', "profile grpo off"),
    ('os.environ.setdefault("AIRA_RSI_WEIGHT_GENERATIONS", "10")',
     'os.environ.setdefault("AIRA_RSI_WEIGHT_GENERATIONS", "6")',
     "profile weight generations"),
    ('os.environ.setdefault("AIRA_META_TRIALS", "5")',
     'os.environ.setdefault("AIRA_META_TRIALS", "3")', "profile meta trials"),
    ('os.environ.setdefault("AIRA_GRPO_EPOCHS", "3")',
     'os.environ.setdefault("AIRA_GRPO_EPOCHS", "1")', "profile grpo epochs"),
]:
    replace_in_cell(idx, _old, _new, _label)

_quick_pairs = [
    ("os.environ['AIRA_RSI_SEEDS'] = '42'",
     "os.environ.setdefault('AIRA_RSI_SEEDS', '42')", "quick seeds env"),
    ("os.environ['AIRA_RSI_WEIGHT_GENERATIONS'] = '2'",
     "os.environ['AIRA_RSI_WEIGHT_GENERATIONS'] = '6'", "quick generations"),
    ("os.environ['AIRA_GRPO_GROUP_SIZE'] = '4'",
     "os.environ['AIRA_GRPO_GROUP_SIZE'] = '8'", "quick grpo group"),
    ("os.environ['AIRA_GRPO_TASKS'] = '2'",
     "os.environ['AIRA_GRPO_TASKS'] = '8'", "quick grpo tasks"),
    ("os.environ['AIRA_GRPO_EPOCHS'] = '2'",
     "os.environ['AIRA_GRPO_EPOCHS'] = '1'", "quick grpo epochs"),
    ("os.environ['AIRA_GRPO_MAX_TOKENS'] = '128'",
     "os.environ['AIRA_GRPO_MAX_TOKENS'] = '256'", "quick grpo tokens"),
    ("os.environ['AIRA_META_TRIALS'] = '2'",
     "os.environ['AIRA_META_TRIALS'] = '3'", "quick meta trials"),
    ("os.environ['AIRA_PROPOSAL_ATTEMPTS'] = '3'",
     "os.environ['AIRA_PROPOSAL_ATTEMPTS'] = '5'", "quick proposals"),
    ("os.environ['AIRA_WARMUP_EXAMPLES'] = '64'",
     "os.environ['AIRA_WARMUP_EXAMPLES'] = '256'", "quick warmup"),
]
_quick_hits = [
    _i for _i, _cell in enumerate(nb["cells"])
    if _cell.get("cell_type") == "code"
    and "os.environ['AIRA_RSI_WEIGHT_GENERATIONS'] = '2'" in cell_text(_cell)
]
if len(_quick_hits) == 1:
    idx = _quick_hits[0]
    for old, new, label in _quick_pairs:
        replace_in_cell(idx, old, new, label)
    replace_in_cell(
        idx,
        "os.environ['AIRA_RSI_RESUME'] = '1'",
        "os.environ['AIRA_RSI_RESUME'] = '1'\n"
        "# RSI stability pilot: SFT-only first. Re-enable GRPO only after an\n"
        "# SFT candidate is promoted (then it runs at AIRA_GRPO_LR_SCALE of SFT LR).\n"
        "os.environ['AIRA_ENABLE_GRPO'] = '0'\n"
        "os.environ['AIRA_GRPO_LR_SCALE'] = '0.1'\n"
        "os.environ['AIRA_RSI_ARM_MODE'] = 'low'",
        "quick sft-only pilot",
    )
else:
    print("skip quick-profile replacements (gated Part X variant; "
          "stability defaults are set in the profile cell above)")

idx = find_containing("loop_task_ids = _task_env('AIRA_RSI_TASKS') or ['RES-002']")
replace_in_cell(
    idx,
    "    loop_task_ids = _task_env('AIRA_RSI_TASKS') or ['RES-002']",
    "    loop_task_ids = _task_env('AIRA_RSI_TASKS') or ['ALG-004', 'ALG-006', 'RES-002', 'RES-004']",
    "stage12 loop tasks default",
)

idx = find_containing("stage14_task_ids = _task_env('AIRA_RESTEM_TASKS')")
replace_in_cell(
    idx,
    "    ['RES-002', 'ALG-004'] if LIVE_READY else None)",
    "    ['ALG-004', 'ALG-006', 'RES-002', 'RES-004'] if LIVE_READY else None)",
    "stage14 tasks default",
)

# ---------------------------------------------------------------------------
# Round-2 blocker fixes: editor hints, config extraction, Stage 14 error
# propagation, Part X sorting-target encoding.
# ---------------------------------------------------------------------------
idx = find_writefile("agents/self_editor.py")
replace_in_cell(
    idx,
    "            detail = json.dumps(record.get('detail') or {}, sort_keys=True)[:900]\n"
    "            diagnosis_lines.append(",
    "            detail = json.dumps(record.get('detail') or {}, sort_keys=True)[:900]\n"
    "            _fam = record.get('task_family')\n"
    "            if _fam == 'research_reasoning':\n"
    "                _hint = (' hint: researcher JSON needs artifact_type generator, '\n"
    "                         'generator_code, and test sizes including the task n '\n"
    "                         'within dev sizes 4..14')\n"
    "            elif _fam == 'code_improvement':\n"
    "                _hint = (' hint: solver JSON needs generator_code with '\n"
    "                         'pure-Python build_network(n), no imports or prints, '\n"
    "                         'verified for every requested n')\n"
    "            elif _fam == 'algorithmic_reasoning':\n"
    "                _hint = (' hint: solver JSON needs comparators with integer '\n"
    "                         'i<j pairs that sort every binary input for n')\n"
    "            else:\n"
    "                _hint = ''\n"
    "            diagnosis_lines.append(",
    "self_editor diagnosis hints",
)
replace_in_cell(
    idx,
    "                    detail))\n        else:",
    "                    detail) + _hint)\n        else:",
    "self_editor hint append",
)
replace_in_cell(
    idx,
    """        if rel == 'agent_config.json':
            try:
                config_obj = json.loads(replace)
            except ValueError:
                config_obj = None
            if not isinstance(config_obj, dict):
                raise SelfEditorError(
                    'modification %d must replace agent_config.json with a JSON '
                    'object' % index)""",
    """        if rel == 'agent_config.json':
            try:
                config_obj = json.loads(replace)
            except ValueError:
                try:
                    config_obj = _first_json_object(replace)
                except Exception:  # pylint: disable=broad-exception-caught
                    config_obj = None
            if not isinstance(config_obj, dict):
                raise SelfEditorError(
                    'modification %d must replace agent_config.json with a JSON '
                    'object' % index)
            # Re-serialize the extracted object so surrounding prose from the
            # model reply cannot corrupt the file. Values are NOT clamped:
            # runtime validation in _apply_modifications still rejects
            # out-of-range values (existing tests rely on that).
            replace = json.dumps(config_obj, sort_keys=True)""",
    "self_editor config JSON extraction",
)

_stage14_hits = [
    _i for _i, _cell in enumerate(nb["cells"])
    if _cell.get("cell_type") == "code"
    and "def apply_fn(agent, completion, index):" in cell_text(_cell)
    and "ReST-EM apply" in cell_text(_cell)
]
if len(_stage14_hits) != 1:
    raise SystemExit("stage14 demo apply_fn hits=%s" % _stage14_hits)
idx = _stage14_hits[0]
replace_in_cell(
    idx,
    """    except Exception as exc:
        print('  ReST-EM apply %d failed: %s: %s'
              % (index, type(exc).__name__, str(exc)[:300]))
        return None""",
    """    except Exception as exc:
        print('  ReST-EM apply %d failed: %s: %s'
              % (index, type(exc).__name__, str(exc)[:300]))
        raise  # rest_em_round captures this and feeds it to the next sample""",
    "stage14 apply_fn propagates errors",
)

idx = find_writefile("rsi_full_experiment.py")
_cell = nb["cells"][idx]
_text = cell_text(_cell)
_old_target = "target = sorting_seed(task['n'])"
if _text.count(_old_target) != 2:
    raise SystemExit("partx sorting target occurrences=%d (expected 2)"
                     % _text.count(_old_target))
set_text(_cell, _text.replace(
    _old_target,
    "target = {'comparators': [list(pair) for pair in sorting_seed(task['n'])]}"))
PATCHED_IDS.add(id(_cell))
print("patched %-30s cell %d (x2)" % ("partx sorting target dict", idx))

# ---------------------------------------------------------------------------
# Append run-order cell
# ---------------------------------------------------------------------------
note = """## RSI-patched copy — run order (finish line)

This copy patches the failure causes found in the saved run. It does **not** claim RSI by itself.

1. Run the inserted Drive/persistent-state setup cell **before** the session/state-root cell, and verify it prints a persistent `AIRA_STATE_ROOT` (not the ephemeral warning). The saved run used ephemeral `/content/aira_state`.
2. Run Parts I-IX as demos/tests (skip the Part X launch cell on the first pass), then Part XI.
3. **Stage 12 pilot first:** run the inserted pilot-env cell before the Stage 12 demo (`AIRA_RSI_CAMPAIGN=0`, demo generations 5, editor temperature 0.7; solver config stays 0.0). Parent checker failures now enter the editor prompt.
4. If the pilot accepts >=1 generation and evolves `prompts/editor.md`, run the campaign seeds **42,43,44** for 6-8 generations, then paired editor advantage (targets=2, attempts=3).
5. **Stage 14** only after a positive self-edit exists. Apply errors/no-gain results now rewrite the next sample prompt.
6. **Part X stability pilot:** quick profile is SFT-only (`AIRA_ENABLE_GRPO=0`), Low-LR arm mode, 6 generations, seed 42 by default. For the Part X gate pre-set `AIRA_RSI_SEEDS=42,43,44` before the launch cell (the quick profile now uses `setdefault` for seeds) and require both hidden CIs to exclude 0.
7. Freeze the winner, run hidden final proof **once**, last. `rsi_established` flips only through the strict `pilot_rsi_gate` criteria printed in `campaign_state.json` / `aggregate_metrics.json`.
"""
nb["cells"].append({
    "cell_type": "markdown",
    "metadata": {},
    "source": note.splitlines(True),
})

# Insert the two setup cells the user must not lose after a runtime reset:
# (1) persistent-state/Drive setup before the session cell, (2) Stage 12
# pilot env immediately before the Stage 12 demo cell.
setup_source = """import os

# --- Persistent state setup: run this BEFORE the session/state-root cell ---
# On Colab this mounts Drive and points AIRA_STATE_ROOT at persistent
# storage, so a runtime reset does not delete experiment state again.
# On Kaggle/other runtimes, pre-set AIRA_STATE_ROOT to a writable
# persistent path (or attach a dataset named aira-state) before the next cell.
if not os.environ.get('AIRA_STATE_ROOT'):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        _persistent_root = '/content/drive/MyDrive/aira_state'
        os.makedirs(_persistent_root, exist_ok=True)
        os.environ['AIRA_STATE_ROOT'] = _persistent_root
        print('AIRA_STATE_ROOT set to persistent Drive path:', _persistent_root)
    except Exception as _exc:
        print('Drive mount skipped (non-Colab runtime?):',
              type(_exc).__name__, _exc)
        print('Set AIRA_STATE_ROOT to a writable persistent path before '
              'running the next cell if you are not on Colab.')
print('AIRA_STATE_ROOT =',
      os.environ.get('AIRA_STATE_ROOT') or '(unset - notebook will auto-detect)')
"""
nb["cells"].insert(2, {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": setup_source.splitlines(True),
})

pilot_source = """import os

# --- Stage 12 pilot settings (patched RSI copy) ---
# Pilot first: do not spend the 3-seed campaign budget until the demo loop
# below shows an accepted generation with editor evolution. After a passing
# pilot, change AIRA_RSI_CAMPAIGN to '1' and rerun the demo cell.
os.environ['AIRA_RSI_CAMPAIGN'] = '0'
os.environ['AIRA_RSI_GENERATIONS'] = '5'
os.environ['AIRA_RSI_EDITOR_TEMPERATURE'] = '0.7'
print('Stage 12 pilot env:', {
    _k: os.environ.get(_k) for _k in (
        'AIRA_RSI_CAMPAIGN', 'AIRA_RSI_GENERATIONS',
        'AIRA_RSI_EDITOR_TEMPERATURE', 'AIRA_RSI_TASKS')})
"""
_demo_idx = None
for _i, _cell in enumerate(nb["cells"]):
    if _cell.get("cell_type") == "code" and "# Stage 12 demo" in cell_text(_cell):
        _demo_idx = _i
        break
if _demo_idx is None:
    raise SystemExit("Stage 12 demo cell not found")
nb["cells"].insert(_demo_idx, {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": pilot_source.splitlines(True),
})
print("inserted persistent-state setup cell at index 2 and "
      "Stage 12 pilot env cell before demo at index", _demo_idx)

# Clear stale outputs so old results cannot be mistaken for fresh runs.
# Copy mode: clear everything (the source keeps the evidence). In-place
# mode (SRC == DST): clear only the cells this script changed, preserving
# saved outputs in untouched cells.
_inplace = os.path.abspath(SRC) == os.path.abspath(DST)
for _cell in nb["cells"]:
    if _cell.get("cell_type") == "code" and (
            not _inplace or id(_cell) in PATCHED_IDS):
        _cell["outputs"] = []
        _cell["execution_count"] = None

os.makedirs(os.path.dirname(DST), exist_ok=True)
with open(DST, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", DST, "cells", len(nb["cells"]))


def writefile_code(name):
    cell = nb["cells"][find_writefile(name)]
    text = cell_text(cell)
    return text.split("\n", 1)[1] if text.startswith("%%writefile") else text


# Syntax-check every patched writefile cell.
patched_files = [
    "agents/self_editor.py",
    "rsi/recursive_loop.py",
    "rsi/editor_advantage.py",
    "training/rest_em.py",
    "rsi/campaign.py",
    "rsi_full_experiment.py",
]
codes = {}
for name in patched_files:
    code = writefile_code(name)
    compile(code, name, "exec")
    codes[name] = code
    print("compile ok:", name)

# Behaviour check 1: campaign gate stays False without evidence, True only
# when a fabricated complete evidence packet satisfies every criterion.
ctree = ast.parse(codes["rsi/campaign.py"])
gate_fn = [n for n in ctree.body
           if isinstance(n, ast.FunctionDef) and n.name == "pilot_rsi_gate"][0]
gns = {}
exec(ast.get_source_segment(codes["rsi/campaign.py"], gate_fn), gns)
gate = gns["pilot_rsi_gate"]
agg = {
    "seeds": 3, "accepted": 6, "seeds_with_positive_gain": 2,
    "seeds_with_positive_editor_advantage": 2,
    "editor_advantage_ci": {"mean": 0.2, "low": 0.05, "high": 0.4},
    "reward_gain_sign_test": {"significant": True},
    "editor_advantage_sign_test": {"significant": True},
}
rec = {"summary": {"compounding": {"status": "COMPOUNDING_SIGNAL"}},
       "hidden_replication": {"candidate_was_promoted": True,
                              "summary": {"mean": 0.25}}}
assert gate(agg, [])["established"] is False
assert gate(agg, [rec, rec, rec])["established"] is True
assert gate({}, [])["established"] is False
print("gate checks ok")

# Behaviour check 2: ReST-EM feeds the apply failure into the next prompt.
rtree = ast.parse(codes["training/rest_em.py"])


class _RestEMError(Exception):
    pass


rns = {"RestEMError": _RestEMError, "CLAIM": "REST_EM_OUTER_LOOP_ONLY"}
for fname in ("binary_reward", "build_sft_examples", "rest_em_round"):
    fn = [n for n in rtree.body
          if isinstance(n, ast.FunctionDef) and n.name == fname][0]
    exec(ast.get_source_segment(codes["training/rest_em.py"], fn), rns)


class _Fake:
    def __init__(self, vid):
        self.version_id = vid


prompts_seen = []


def sample_fn(provider, prompt, index):
    prompts_seen.append(prompt)
    return "bad" if index == 0 else "good"


def apply_fn(agent, completion, index):
    return None if completion == "bad" else _Fake("A001")


def evaluate_fn(agent):
    return 0.9 if getattr(agent, "version_id", None) == "A001" else 0.5


report = rns["rest_em_round"](
    "base prompt", object(), _Fake("A000"), sample_fn, apply_fn,
    evaluate_fn, lambda examples: {"trained": True}, samples=2)
assert report["records"][0]["reward"] == 0
assert report["records"][1]["reward"] == 1
assert "failed to apply" in prompts_seen[1]
assert report["sft_examples"] == 1 and report["trained"] is True
print("rest_em feedback checks ok")
print("PATCH SCRIPT DONE")
