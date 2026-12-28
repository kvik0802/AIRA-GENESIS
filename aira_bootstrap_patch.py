from pathlib import Path

path = Path("/kaggle/working/rsi_full_experiment.py")
if not path.exists():
    path = Path(__file__).with_name("rsi_full_experiment.py")
source = path.read_text(encoding="utf-8")

marker = "# AIRA_VERIFIED_BOOTSTRAP_V1"
anchor = "    if not seed_examples:\n"
addition = '''    # AIRA_VERIFIED_BOOTSTRAP_V1
    # Deterministic, independently checked training-only examples.
    bootstrap_rng = random.Random(81273)
    bootstrap_used = set(excluded) | {item[2] for item in seed_tasks}
    bootstrap_pool = []
    for attempt in range(100000):
        if len(bootstrap_pool) >= 2000:
            break
        family = ("math", "algebra", "logic")[attempt % 3]
        if family == "math":
            a, b, c = (bootstrap_rng.randint(1, 20) for _ in range(3))
            raw = {"family": family, "expression": "(%d+%d)*%d" % (a,b,c)}
        elif family == "algebra":
            a = bootstrap_rng.randint(2, 12)
            b = bootstrap_rng.randint(-20, 20)
            x = bootstrap_rng.randint(-6, 6)
            raw = {"family": family, "a": a, "b": b, "c": a*x+b}
        else:
            names = bootstrap_rng.sample(list("ABCDEFGH"), bootstrap_rng.randint(3, 5))
            edges = [[names[i], names[i+1]] for i in range(len(names)-1)]
            bootstrap_rng.shuffle(edges)
            raw = {"family": family, "names": names, "before": edges,
                   "query": bootstrap_rng.randrange(len(names))}
        try:
            item = checked_task(raw)
        except (ValueError, SyntaxError, TypeError):
            continue
        if item[2] not in bootstrap_used:
            bootstrap_used.add(item[2])
            bootstrap_pool.append(item)
    if len(bootstrap_pool) != 2000:
        raise RuntimeError("Could not generate the bootstrap pool")
    for task, reference, key in bootstrap_pool[:800]:
        if answer_valid(task, reference, reference):
            seed_examples.append(encode(task_prompt(task), json.dumps(reference)))
    starter_levels = json.dumps({f: 2 for f in
        ("math", "algebra", "logic", "algorithm", "identity", "quadratic", "system", "code")},
        sort_keys=True)
    for offset in range(800, 2000, 6):
        group = bootstrap_pool[offset:offset+6]
        seed_examples.append(encode(creation_prompt(starter_levels, 6),
                                   json.dumps({"tasks": [item[0] for item in group]})))
    seen.update(item[2] for item in bootstrap_pool)
    if rank == 0:
        print("Verified bootstrap examples:", len(seed_examples),
              "| evaluation items excluded", flush=True)

'''
if marker in source:
    print("Bootstrap patch already present.")
else:
    if source.count(anchor) != 1:
        raise RuntimeError("Unexpected training script version; no changes made.")
    updated = source.replace(anchor, addition + anchor, 1)
    compile(updated, str(path), "exec")
    path.write_text(updated, encoding="utf-8")
    print("Verified bootstrap patch applied.")
