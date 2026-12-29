"""Materialize %%writefile cells from the patched notebook into a temp project."""
import json
import os
import sys

NB = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\vicky\Downloads\AIRA_Genesis_RSI_patched.ipynb"
ROOT = r"C:\Users\vicky\AppData\Local\Temp\opencode\aira_rsi_test"

with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

count = 0
for cell in nb["cells"]:
    if cell.get("cell_type") != "code":
        continue
    src = cell.get("source", [])
    text = "".join(src) if isinstance(src, list) else str(src)
    if not text.startswith("%%writefile "):
        continue
    first, _, rest = text.partition("\n")
    rel = first[len("%%writefile "):].strip()
    if os.path.isabs(rel) or rel.startswith(".."):
        raise SystemExit("unsafe writefile path: %r" % rel)
    dest = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        f.write(rest)
    count += 1
print("materialized", count, "files into", ROOT)
