from pathlib import Path

path = Path("/kaggle/working/rsi_full_experiment.py")
if not path.exists():
    path = Path(__file__).with_name("rsi_full_experiment.py")
s = path.read_text(encoding="utf-8")

helpers = '''
# AIRA_CURRICULUM_EXPANSION_V1
def math_words(expression):
    """Render the supported arithmetic AST without changing its meaning."""
    ops = {ast.Add: "sum", ast.Sub: "difference", ast.Mult: "product"}
    def render(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return "the %s of (%s) and (%s)" % (
                ops[type(node.op)], render(node.left), render(node.right))
        raise ValueError("Unsupported expression")
    expression_value(expression)
    return render(ast.parse(expression, mode="eval").body)


def expanded_math_tasks(excluded, use_web=False, count=100):
    """Return checked, unique arithmetic tasks and their provenance."""
    import re
    rng = random.Random(94201)
    used, items = set(excluded), []
    def add(expression, source):
        try:
            item = checked_task({"family": "math", "expression": expression})
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return False
        if item[2] in used:
            return False
        used.add(item[2])
        items.append((item, source))
        return True
    if use_web:
        from datasets import load_dataset
        records = load_dataset("openai/gsm8k", "main", split="train",
                               streaming=True, trust_remote_code=False)
        for index, record in enumerate(records):
            if index >= 1000 or len(items) >= count:
                break
            # Only accept independently checked arithmetic annotations.
            # The original word problem is never used as a training prompt.
            for expr, result in re.findall(r"<<([^<>\\n=]+)=(-?[0-9,]+)>>",
                                           record.get("answer", "")):
                if len(items) >= count:
                    break
                expr = expr.strip()
                try:
                    value = int(result.replace(",", ""))
                    if expression_value(expr) == value:
                        add(expr, "openai/gsm8k:train")
                except (ValueError, SyntaxError, TypeError, RecursionError):
                    continue
    for _ in range(100000):
        if len(items) >= count:
            break
        a, b, c = (rng.randint(1, 30) for _ in range(3))
        expression = rng.choice(("(%d+%d)*%d", "%d*%d-%d", "(%d-%d)+%d")) % (a,b,c)
        add(expression, "synthetic")
    return items

'''

block = '''    # AIRA_EXPANSION_TRAIN_V1
    use_web = os.environ.get("AIRA_EXPAND_WEB", "0") == "1"
    payload = [None]
    if rank == 0:
        try:
            payload[0] = {"items": expanded_math_tasks(seen, use_web=use_web)}
        except Exception as exc:
            payload[0] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    if distributed:
        dist.broadcast_object_list(payload, src=0, device=device)
    if "error" in payload[0]:
        raise RuntimeError("Curriculum expansion failed: " + payload[0]["error"])
    expanded = payload[0]["items"]
    for (task, reference, key), source in expanded:
        if not answer_valid(task, reference, reference):
            continue
        words = math_words(task["expression"])
        prompts = [
            "Calculate %s. Return only JSON with an integer answer field." % words,
            "Evaluate this arithmetic expression: %s. Return only JSON with an integer answer field."
            % task["expression"],
        ]
        for prompt in prompts:
            seed_examples.append(encode(prompt, json.dumps(reference)))
        seen.add(key)
    if rank == 0:
        from collections import Counter
        print("Expanded tasks by source:", dict(Counter(src for _, src in expanded)),
              "| total bootstrap examples:", len(seed_examples), flush=True)

'''

if "# AIRA_EXPANSION_TRAIN_V1" in s:
    print("Curriculum expansion already installed.")
else:
    a = "\ndef reasoning_suite("
    b = "    if not seed_examples:\n"
    if s.count(a) != 1 or s.count(b) != 1:
        raise RuntimeError("Unexpected script version; no changes made.")
    s = s.replace(a, helpers + a, 1).replace(b, block + b, 1)
    # Keep resume runs with different data settings separate.
    old = "'optimizer': optimizer, 'generations': generations, 'meta_trials': meta_trials}"
    new = ("'optimizer': optimizer, 'generations': generations, 'meta_trials': meta_trials, "
           "'expand_web': os.environ.get('AIRA_EXPAND_WEB', '0')}")
    if old not in s:
        raise RuntimeError("Resume signature not found; no changes made.")
    s = s.replace(old, new, 1)
    compile(s, str(path), "exec")
    path.write_text(s, encoding="utf-8")
    print("Verified curriculum expansion installed.")
