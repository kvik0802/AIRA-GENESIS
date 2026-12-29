"""Audit the in-place patched Unified notebook against every requested change."""
import json
import os
import sys

NB_PATH = r"C:\Users\vicky\AIRA-GENESIS\AIRA_Genesis_Unified_v1.3.ipynb"
FOLDER = r"C:\Users\vicky\AIRA-GENESIS"

fails = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if extra else ""))
    if not cond:
        fails.append(name)


def cell_text(cell):
    src = cell.get("source", [])
    return "".join(src) if isinstance(src, list) else str(src)


nb = json.load(open(NB_PATH, encoding="utf-8"))
cells = nb["cells"]
texts = [cell_text(c) for c in cells]
whole = "\n".join(texts)


def find_writefile(name):
    for i, t in enumerate(texts):
        if t.startswith("%%writefile " + name):
            return t
    return ""


check("file exists", os.path.isfile(NB_PATH), NB_PATH)
check("186 cells (all frontier modules + wiring + demo)", len(cells) == 186, len(cells))
check("no extra patched notebook in folder",
      not os.path.exists(os.path.join(FOLDER, "AIRA_Genesis_RSI_patched.ipynb")))

# Setup cells
check("cell2 persistent-state setup before session cell",
      "Persistent state setup" in texts[2] and "drive.mount" in texts[2]
      and "AIRA_STATE_ROOT" in texts[2] and "KERNEL_STARTED_AT" in texts[3])
pilot_idx = [i for i, t in enumerate(texts)
             if "Stage 12 pilot settings (patched RSI copy)" in t]
check("pilot env cell exists", len(pilot_idx) == 1, pilot_idx)
if pilot_idx:
    p = texts[pilot_idx[0]]
    check("pilot env values",
          "os.environ.setdefault('AIRA_RSI_CAMPAIGN', '1')" in p
          and "os.environ.setdefault('AIRA_RSI_GENERATIONS', '5')" in p
          and "os.environ.setdefault('AIRA_RSI_EDITOR_TEMPERATURE', '0.7')" in p)
    check("pilot cell immediately before Stage 12 demo",
          "# Stage 12 demo" in texts[pilot_idx[0] + 1])

# Stage 12 editor: diagnosis + constraints
se = find_writefile("agents/self_editor.py")
check("build_edit_prompt diagnosis param",
      "diagnosis=None" in se and "diagnosis_lines" in se)
check("diagnosis section in prompt",
      "Parent evaluation diagnosis (deterministic checker records" in se)
check("no-noop + config bounds constraints",
      "no no-op edits" in se and "max_steps in [1,3]" in se)

# Stage 12 loop: parent pre-eval, diagnosis prompt, editor temp, reuse
rl = find_writefile("rsi/recursive_loop.py")
check("recursive_loop editor_temperature helper",
      "def editor_temperature" in rl and "AIRA_RSI_EDITOR_TEMPERATURE" in rl)
check("parent evaluated exactly once (pre-eval, reused)",
      rl.count("\n        parent_result = agent_evaluator.evaluate_agent") == 1)
pre = rl.find("\n        parent_result = agent_evaluator.evaluate_agent")
attempt = rl.find("for _attempt in range(total_tries):")
check("parent pre-eval before editor attempts", 0 <= pre < attempt,
      (pre, attempt))
check("diagnosis passed to editor with signature fallback",
      "diagnosis=parent_diagnosis" in rl and "except TypeError" in rl)
check("editor temp used in loop", "temperature=editor_temperature()" in rl)
check("discarded generation includes parent tokens",
      "'parent_tokens'" in rl)

ea = find_writefile("rsi/editor_advantage.py")
check("editor_advantage editor temp",
      "def editor_temperature" in ea and "temperature=editor_temperature()" in ea)

# Stage 14 ReST-EM feedback
re_ = find_writefile("training/rest_em.py")
check("rest_em current_prompt feedback",
      "current_prompt = prompt" in re_ and "current_prompt" in re_)
check("rest_em apply error capture + feedback text",
      "completion_error" in re_ and "failed to apply" in re_
      and "gave no validation gain" in re_)

# Campaign gate + report
cp = find_writefile("rsi/campaign.py")
check("self_editor per-family diagnosis hints",
      "_fam == 'research_reasoning'" in se and "+ _hint" in se)
check("self_editor config JSON extraction (no clamp)",
      "_first_json_object(replace)" in se
      and "replace = json.dumps(config_obj, sort_keys=True)" in se)
check("stage14 demo apply errors propagate to rest_em feedback",
      "rest_em_round captures this and feeds it to the next sample" in whole)
check("campaign pilot_rsi_gate defined", "def pilot_rsi_gate" in cp)
check("campaign gate wired into result",
      "aggregate['pilot_rsi_gate'] = gate" in cp
      and "'pilot_rsi_gate': gate" in cp)
check("campaign report conditional gate text",
      "Pilot RSI gate established under the pilot definition" in cp
      and "the rsi_established flag stays False" in cp)

# Part X file changes
px = find_writefile("rsi_full_experiment.py")
check("partx GRPO LR scale (env+validation+call)",
      "AIRA_GRPO_LR_SCALE" in px and "0 < grpo_lr_scale" in px
      and "lr * grpo_lr_scale" in px)
check("partx low arm mode",
      "AIRA_RSI_ARM_MODE" in px and "arm_mode == 'low'" in px)
check("partx launch pilot gate",
      "pilot_gate" in px and "measured_ready" in px
      and "hidden_gain_ci low must be > 0" in px)
check("partx sorting targets encoded as comparator dicts",
      "target = {'comparators': [list(pair) for pair in sorting_seed(task['n'])]}" in px
      and "target = sorting_seed(task['n'])" not in px)

# Profile defaults (stability pilot via profile cell for gated variant)
profile = next(t for t in texts if 'os.environ.setdefault("AIRA_RSI_EDITOR_RETRIES"' in t)
for needle, label in [
    ('"AIRA_RSI_EDITOR_RETRIES", "5"', "editor retries 5"),
    ('"AIRA_RSI_EDITOR_TEMPERATURE", "0.7"', "editor temp 0.7"),
    ('"AIRA_RSI_PAIRED_EDIT_RETRIES", "3"', "paired retries 3"),
    ('"AIRA_RSI_CAMPAIGN_SEEDS", "42,43,44"', "campaign seeds 42,43,44"),
    ("'AIRA_RSI_ARM_MODE': 'explore'", "full 80GB arm mode explore"),
    ("'AIRA_RSI_ARM_MODE': 'low'", "low-VRAM arm mode low"),
    ('"AIRA_RSI_EDITOR_ATTEMPTS", "3"', "editor attempts 3"),
    ("'AIRA_GRPO_GROUP_SIZE': '8'", "GRPO group 8"),
    ("'AIRA_GRPO_LR_SCALE': '0.1'", "grpo lr scale 0.1"),
    ('"1" if _full_weight_gpu else "0"', "auto full Part X on 80GB, opt-in otherwise"),
    ("'AIRA_ENABLE_GRPO': '1'", "GRPO on for 80GB full profile"),
    ("'AIRA_RSI_WEIGHT_GENERATIONS': '10'", "weight generations 10 on 80GB"),
    ("'AIRA_RSI_WEIGHT_GENERATIONS': '6'", "weight generations 6 low-VRAM"),
    ("'AIRA_META_TRIALS': '5'", "meta trials 5 on 80GB"),
    ("'AIRA_META_TRIALS': '3'", "meta trials 3 low-VRAM"),
    ('"AIRA_RESTEM_SAMPLES", "8"', "restem samples 8"),
]:
    check("profile: " + label, needle in profile)

# Demo defaults widened
check("stage12 demo loop tasks widened",
      "['ALG-004', 'ALG-006', 'RES-002', 'RES-004']" in whole)
check("gated Part X launch variant preserved",
      "Full weight experiment disabled" in whole
      and "AIRA_FINETUNE" in whole)
check("lora weight pilot module embedded",
      any(t.startswith("%%writefile training/lora_weight_pilot.py") for t in texts))
check("lora pilot profile defaults",
      'AIRA_LORA_PILOT", "1"' in whole
      and 'AIRA_LORA_PILOT_GENERATIONS", "3"' in whole)
check("strict live default probes CUDA",
      "_torch_profile_probe.cuda.is_available()" in whole)
check("auto weakest live tasks",
      "AUTO LOOP TASKS" in whole)
check("no hard-coded AIRA_RSI_TASKS default",
      "No hard-coded AIRA_RSI_TASKS" in whole)
check("quick-run env cell present (FINETUNE=0, live TaIL, seeds=42, gen=2, campaign=0)",
      "%env AIRA_FINETUNE=0" in whole and "%env AIRA_LIVE_TWIL=1" in whole
      and "%env AIRA_RSI_SEEDS=42" in whole and "%env AIRA_RSI_GENERATIONS=2" in whole
      and "%env AIRA_RSI_CAMPAIGN=0" in whole
      and "%env AIRA_CODE_SELF_MOD_GENERATIONS=1" in whole
      and "%env AIRA_SKILL_ENV_ROUNDS=1" in whole)
for _mod in ("evaluation/benchmark_suite.py", "agents/skill_library.py",
             "rsi/code_self_modification.py", "training/self_edit_rl.py",
             "training/self_reward.py"):
    check("frontier module embedded: " + _mod,
          any(t.startswith("%%writefile " + _mod) for t in texts))
check("frontier demo cell present", "Part XVI demo" in whole)
for _mod in ("governance/sandbox_runner.py", "agents/skill_environment.py",
             "training/llm_judge.py", "rsi/code_mutation_loop.py"):
    check("remaining frontier module embedded: " + _mod,
          any(t.startswith("%%writefile " + _mod) for t in texts))
check("multi-node launcher helpers present",
      "def multinode_settings" in whole and "def worker_launch_command" in whole)
check("HF benchmark loader present", "def load_huggingface_benchmark" in whole)
check("skill environment live wiring present", "SKILL ENVIRONMENT:" in whole)
check("sandbox wrapper wired into mutation lab", "AIRA_MUTATION_SANDBOX" in whole)
check("frontier live wiring cell present",
      "CODE SELF-MODIFICATION LOOP:" in whole and "BENCHMARK RESULT:" in whole)
check("profile wires editor RL, skill lib, self-reward paths",
      'AIRA_RSI_EDITOR_RL", "1"' in whole
      and 'AIRA_SKILL_LIBRARY_PATH' in whole
      and 'AIRA_SELF_REWARD_PATH' in whole)
check("lora weight pilot demo cell",
      "LORA WEIGHT PILOT SUMMARY" in whole)

# Appended run-order markdown
check("run-order markdown last cell",
      "RSI-patched copy" in texts[-1] and "run order" in texts[-1])

print("\nRESULT:", "ALL PASS" if not fails else "%d FAILURES: %s" % (len(fails), fails))
sys.exit(1 if fails else 0)
