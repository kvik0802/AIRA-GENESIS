"""Targeted blocker fixes applied in-place to the Unified notebook.

Fixes (on top of patch_rsi_notebook.py output):
1. self_editor: per-family diagnosis hints so the editor targets the right
   prompt file with the right schema constraints.
2. self_editor: agent_config replacements may embed the JSON object in
   surrounding text (extract first JSON object). Out-of-range values are
   still rejected later by runtime validation (existing tests preserved).
3. Stage 14 demo: apply_fn re-raises apply errors so rest_em_round captures
   the real SelfEditorError and feeds it into the next sample prompt.
4. Part X: sorting-network targets are encoded as {"comparators": [[i,j]]}
   (previously a list of tuples that always failed answer_valid, so every
   algorithm training example was silently discarded).

Usage: python fix_rsi_blockers.py [notebook_path]
Default target is the in-place file in AIRA-GENESIS.
"""
import json
import os
import sys

NB_PATH = sys.argv[1] if len(sys.argv) > 1 else (
    r"C:\Users\vicky\AIRA-GENESIS\AIRA_Genesis_Unified_v1.3.ipynb")

with open(NB_PATH, encoding="utf-8") as f:
    nb = json.load(f)


def cell_text(cell):
    src = cell.get("source", [])
    return "".join(src) if isinstance(src, list) else str(src)


def set_text(cell, text):
    cell["source"] = text.splitlines(True)


def find_writefile(name):
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code" and cell_text(cell).startswith(
                "%%writefile " + name):
            return i
    raise SystemExit("writefile cell not found: " + name)


def find_containing(snippet):
    hits = [i for i, c in enumerate(nb["cells"])
            if c.get("cell_type") == "code" and snippet in cell_text(c)]
    if len(hits) != 1:
        raise SystemExit("snippet %r hits=%s" % (snippet[:60], hits))
    return hits[0]


def find_apply_demo():
    hits = [i for i, c in enumerate(nb["cells"])
            if c.get("cell_type") == "code"
            and "def apply_fn(agent, completion, index):" in cell_text(c)
            and "ReST-EM apply" in cell_text(c)]
    if len(hits) != 1:
        raise SystemExit("apply demo hits=%s" % hits)
    return hits[0]


patched_ids = set()


def replace_once(idx, old, new, label):
    cell = nb["cells"][idx]
    text = cell_text(cell)
    n = text.count(old)
    if n != 1:
        raise SystemExit("%s: expected 1 occurrence in cell %d, got %d"
                         % (label, idx, n))
    set_text(cell, text.replace(old, new, 1))
    patched_ids.add(id(cell))
    print("patched %-30s cell %d" % (label, idx))


# --- 1+2. self_editor: diagnosis hints + agent_config JSON extraction ---
idx = find_writefile("agents/self_editor.py")
replace_once(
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
replace_once(
    idx,
    "                    detail))\n        else:",
    "                    detail) + _hint)\n        else:",
    "self_editor hint append",
)
replace_once(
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

# --- 3. Stage 14 demo: apply errors propagate into rest_em feedback ---
idx = find_apply_demo()
replace_once(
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

# --- 4. Part X: sorting-network targets encoded as comparator dicts ---
idx = find_writefile("rsi_full_experiment.py")
cell = nb["cells"][idx]
text = cell_text(cell)
old_target = "target = sorting_seed(task['n'])"
count = text.count(old_target)
if count != 2:
    raise SystemExit("partx sorting target occurrences=%d (expected 2)" % count)
set_text(cell, text.replace(
    old_target,
    "target = {'comparators': [list(pair) for pair in sorting_seed(task['n'])]}"))
patched_ids.add(id(cell))
print("patched %-30s cell %d (x%d)" % ("partx sorting target dict", idx, count))

# Clear outputs only on changed cells (preserve untouched evidence).
for cell in nb["cells"]:
    if cell.get("cell_type") == "code" and id(cell) in patched_ids:
        cell["outputs"] = []
        cell["execution_count"] = None

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", NB_PATH, "cells", len(nb["cells"]))

# Compile-check the changed writefile cells + the Stage 14 demo cell.
for name in ("agents/self_editor.py", "rsi_full_experiment.py"):
    t = cell_text(nb["cells"][find_writefile(name)])
    compile(t.split("\n", 1)[1], name, "exec")
    print("compile ok:", name)
demo_idx = find_apply_demo()
compile(cell_text(nb["cells"][demo_idx]), "stage14_demo_cell", "exec")
print("compile ok: stage14 demo cell", demo_idx)
print("BLOCKER FIXES DONE")
