"""Full-weight RSI experiment on independently checkable reasoning tasks.

Run on CUDA GPUs with sufficient memory for full parameter training.
The evaluator and task grammar are fixed outside the trainable model.
"""
import ast
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
from rsi_reasoning_ext import (CODE_DESCRIPTIONS, CODE_KINDS, TRAIN_CODE_KINDS,
    confidence_interval, paired_trial_interval, difficulty, extension_task, extension_valid, extra_suite,
    out_of_distribution_suite, seed_program)


def expression_value(text):
    """Evaluate a small integer expression without executing Python code."""
    if not isinstance(text, str) or len(text) > 180:
        raise ValueError('invalid expression length')
    tree = ast.parse(text, mode='eval')
    def visit(node, depth=0):
        if depth > 8:
            raise ValueError('expression too deep')
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = node.value
            if not 0 <= value <= 99:
                raise ValueError('literal out of range')
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = visit(node.left, depth + 1), visit(node.right, depth + 1)
            value = a + b if isinstance(node.op, ast.Add) else (
                a - b if isinstance(node.op, ast.Sub) else a * b)
        else:
            raise ValueError('unsupported expression')
        if abs(value) > 10**9:
            raise ValueError('result out of range')
        return value
    return visit(tree.body)


def expression_key(text):
    expression_value(text)
    return hashlib.sha256(ast.dump(ast.parse(text, mode='eval')).encode()).hexdigest()


def chat_prompt(tokenizer, prompt):
    """Render the same non-thinking assistant prefix for training and evaluation."""
    if not getattr(tokenizer, 'chat_template', None):
        raise RuntimeError('TwIL requires a tokenizer chat template.')
    text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if text.rfind('<think>') > text.rfind('</think>'):
        raise RuntimeError('The tokenizer did not disable thinking. Check the TwIL chat template.')
    return text


def json_object(text):
    # Ignore any completed reasoning block and reject unfinished ones.
    if '<think>' in text:
        if '</think>' not in text:
            return {}
        text = text.rsplit('</think>', 1)[1]
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == '{':
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
    return {}


def normalized_group_rewards(rewards):
    """Group-relative advantages, with zero signal for equal rewards."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / std for r in rewards] if std > 1e-8 else [0.0] * len(rewards)


def checked_task(raw):
    """Normalize a generated task and compute its independent reference."""
    if not isinstance(raw, dict):
        raise ValueError('task must be an object')
    family = raw.get('family')
    if family == 'math':
        expr = raw.get('expression')
        value = expression_value(expr)
        task = {'family': family, 'expression': ast.unparse(ast.parse(expr, mode='eval').body)}
        reference = {'answer': value}
    elif family == 'algebra':
        a, b, c = (raw.get(k) for k in ('a', 'b', 'c'))
        if not all(type(v) is int and abs(v) <= 100 for v in (a, b, c)) or not a or (c-b) % a:
            raise ValueError('expected an integer solution to a*x+b=c')
        task = {'family': family, 'a': a, 'b': b, 'c': c}
        reference = {'answer': (c-b)//a}
    elif family == 'logic':
        names, edges, query = raw.get('names'), raw.get('before'), raw.get('query')
        if (not isinstance(names, list) or not 3 <= len(names) <= 5 or
            not all(isinstance(n, str) and n in 'ABCDEFGH' and len(n) == 1 for n in names) or
            len(set(names)) != len(names) or type(query) is not int or not 0 <= query < len(names) or
            not isinstance(edges, list) or len(edges) > 20):
            raise ValueError('invalid ordering puzzle')
        if not all(isinstance(e, list) and len(e) == 2 and e[0] in names and
                   e[1] in names and e[0] != e[1] for e in edges):
            raise ValueError('invalid ordering constraint')
        edges = sorted(set(tuple(e) for e in edges))
        solutions = [p for p in itertools.permutations(sorted(names))
                     if all(p.index(a) < p.index(b) for a, b in edges)]
        if len(solutions) != 1:
            raise ValueError('ordering must have exactly one solution')
        task = {'family': family, 'names': sorted(names),
                'before': [list(e) for e in edges], 'query': query}
        reference = {'answer': solutions[0][query]}
    elif family == 'algorithm':
        n, limit = raw.get('n'), raw.get('limit')
        minimum = {3: 3, 4: 5, 5: 9, 6: 12, 7: 16, 8: 19}
        if (type(n) is not int or n not in minimum or type(limit) is not int or
            not minimum[n] <= limit <= n*(n-1)//2):
            raise ValueError('invalid sorting network size or comparator budget')
        task = {'family': family, 'n': n, 'limit': limit}
        reference = None  # A network is checked by exhaustive simulation.
    elif family in ('identity', 'quadratic', 'system', 'code', 'counting', 'modular'):
        return extension_task(raw)
    else:
        raise ValueError('unknown task family')
    key = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
    return task, reference, key


def answer_valid(task, reference, answer):
    if task['family'] in ('identity', 'quadratic', 'system', 'code', 'counting', 'modular'):
        return extension_valid(task, reference, answer)
    if not isinstance(answer, dict):
        return False
    if task['family'] != 'algorithm':
        expected = reference['answer']
        actual = answer.get('answer')
        return type(actual) is type(expected) and actual == expected
    n, pairs = task['n'], answer.get('comparators')
    if not isinstance(pairs, list) or len(pairs) > task['limit']:
        return False
    if not all(isinstance(p, list) and len(p) == 2 and all(type(x) is int for x in p)
               and 0 <= p[0] < p[1] < n for p in pairs):
        return False
    for bits in itertools.product((0, 1), repeat=n):
        values = list(bits)
        for i, j in pairs:
            if values[i] > values[j]:
                values[i], values[j] = values[j], values[i]
        if values != sorted(values):
            return False
    return True


def sorting_seed(n):
    """Batcher odd-even merge network, with padded wires removed."""
    pairs = []
    def merge(lo, length, stride):
        step = stride * 2
        if step < length:
            merge(lo, length, step)
            merge(lo + stride, length, step)
            for i in range(lo + stride, lo + length - stride, step):
                if i + stride < n:
                    pairs.append([i, i + stride])
        elif lo + stride < n:
            pairs.append([lo, lo + stride])
    def sort(lo, length):
        if length > 1:
            half = length // 2
            sort(lo, half)
            sort(lo + half, half)
            merge(lo, length, 1)
    sort(0, 1 << (n - 1).bit_length())
    return {'comparators': pairs}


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
            for expr, result in re.findall(r"<<([^<>\n=]+)=(-?[0-9,]+)>>",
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


def reasoning_suite(seed, per_family, level, excluded=()):
    """Generate reproducible disjoint evaluation tasks with fixed references."""
    rng = random.Random(seed)
    seen = set(excluded)
    result = []
    for family in ('math', 'algebra', 'logic', 'algorithm'):
        added = 0
        for _ in range(10000):
            if added == per_family:
                break
            if family == 'math':
                expr = str(rng.randint(1, 15))
                for _ in range(min(level + 1, 6)):
                    expr = '(%s%s%d)' % (expr, rng.choice('+-*'), rng.randint(1, 12))
                raw = {'family': family, 'expression': expr}
            elif family == 'algebra':
                a, b, x = rng.randint(2, 20), rng.randint(-50, 50), rng.randint(-20, 20)
                raw = {'family': family, 'a': a, 'b': b, 'c': a*x+b}
            elif family == 'logic':
                names = rng.sample(list('ABCDEFGH'), min(3 + level//2, 5))
                edges = [[names[i], names[i+1]] for i in range(len(names)-1)]
                rng.shuffle(edges)
                raw = {'family': family, 'names': names, 'before': edges,
                       'query': rng.randrange(len(names))}
            else:
                # Keep all feasible sizes available across disjoint splits.
                # Difficulty biases sampling without exhausting a tiny size range.
                sizes = list(range(3, 9))
                weights = [1 + max(0, 4 - abs(n - (4 + level // 2))) for n in sizes]
                n = rng.choices(sizes, weights=weights, k=1)[0]
                minimum = {3: 3, 4: 5, 5: 9, 6: 12, 7: 16, 8: 19}[n]
                raw = {'family': family, 'n': n, 'limit': rng.randint(minimum, n*(n-1)//2)}
            try:
                item = checked_task(raw)
            except (ValueError, SyntaxError, TypeError):
                continue
            if item[2] not in seen:
                seen.add(item[2]); result.append(item); added += 1
        else:
            raise ValueError('could not build distinct %s evaluation tasks' % family)
    return result


def combined_suite(seed, count, level, excluded=(), code_kinds=TRAIN_CODE_KINDS):
    excluded = set(excluded)
    base = reasoning_suite(seed, count, level, excluded)
    extra = extra_suite(seed + 17, count, level,
                        set(excluded) | {t[2] for t in base}, code_kinds)
    return base + extra


def atomic_json(path, data):
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(temporary, path)


TWIL_MODEL_ID = 'webAI-Official/TwIL-8B'


def twil_variant():
    """Return '' for the default balanced checkpoint or 'verbose' subfolder."""
    raw = os.environ.get('AIRA_TWIL_VARIANT', '').strip().lower()
    if raw in ('', 'balanced', 'base', 'default'):
        return ''
    if raw == 'verbose':
        return 'verbose'
    raise ValueError("AIRA_TWIL_VARIANT must be 'balanced' or 'verbose'")


def twil_source(model_id=TWIL_MODEL_ID, variant=None):
    """(model_id, from_pretrained kwargs) for the selected TwIL variant."""
    variant = twil_variant() if variant is None else str(variant or '').lower()
    kwargs = {'subfolder': variant} if variant == 'verbose' else {}
    return model_id, kwargs


def training_budget(count, world, optimizer):
    if optimizer not in ('adafactor', 'adamw_torch'):
        raise ValueError('AIRA_FULL_OPTIMIZER must be adafactor or adamw_torch')
    bytes_per_parameter = (12 if world > 1 else 8) if optimizer == 'adafactor' else 16
    grpo = os.environ.get('AIRA_ENABLE_GRPO', '1').lower() in ('1', 'true', 'yes', 'on')
    return count * bytes_per_parameter / world + (10 if grpo else 6) * 2**30


def preflight(world):
    """Check metadata, chat formatting and GPU capacity without loading weights."""
    import torch
    import transformers
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    variant = twil_variant()
    model_id, source_kwargs = twil_source(variant=variant)
    if not torch.cuda.is_available() or world > torch.cuda.device_count():
        raise RuntimeError('Requested CUDA GPUs are unavailable.')
    try:
        config = AutoConfig.from_pretrained(model_id, **source_kwargs)
        revision = getattr(config, '_commit_hash', None)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config)
        count = sum(p.numel() for p in model.parameters())
        del model
    except (ValueError, KeyError, ImportError) as exc:
        raise RuntimeError('Install a Transformers release supporting Granite 4.2 '
                           'and Accelerate before loading TwIL.') from exc
    optimizer = os.environ.get('AIRA_FULL_OPTIMIZER', 'adafactor').lower()
    required = training_budget(count, world, optimizer)
    capacities = [torch.cuda.get_device_properties(i).total_memory for i in range(world)]
    print('TwIL preflight | variant:', variant or 'balanced',
          '| parameters:', format(count, ','),
          '| estimated GiB per GPU:', round(required / 2**30, 1),
          '| GPU capacities GiB:', [round(x / 2**30, 1) for x in capacities],
          '| Transformers:', transformers.__version__, flush=True)
    if min(capacities) < required:
        raise RuntimeError('Insufficient GPU capacity for TwIL full-weight training. '
                           'The estimate is %.1f GiB per GPU with %d GPU(s). '
                           'Use 80 GB A100/H100 GPUs or explicitly choose a different training method.'
                           % (required / 2**30, world))
    tokenizer_kwargs = dict(source_kwargs)
    if revision:
        tokenizer_kwargs['revision'] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    chat_prompt(tokenizer, 'Return JSON with an integer answer for 2+2.')
    print('TwIL metadata and chat-template preflight passed. '
          'Workers will also check free GPU memory.', flush=True)


def launch(state_root):
    """Run independent seeds sequentially, each with its own worker group."""
    import torch
    requested = int(os.environ.get('AIRA_TRAIN_GPUS', min(2, torch.cuda.device_count())))
    if requested < 1 or requested > torch.cuda.device_count():
        raise RuntimeError('Requested CUDA GPU count is unavailable')
    seeds = [int(x) for x in os.environ.get('AIRA_RSI_SEEDS', '42').split(',')]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('AIRA_RSI_SEEDS must contain distinct integers')
    preflight(requested)
    root = os.path.join(os.path.abspath(state_root), 'finetune', 'full_weights_rsi')
    os.makedirs(root, exist_ok=True)
    reports = []
    for seed in seeds:
        env = dict(os.environ, AIRA_RSI_SEED=str(seed))
        command = ([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                    '--nproc_per_node=%d' % requested] if requested > 1 else [sys.executable])
        subprocess.run(command + [os.path.abspath(__file__), '--worker',
                                  os.path.abspath(state_root)], env=env, check=True)
        with open(os.path.join(root, 'seed_%d' % seed, 'metrics.json'), encoding='utf-8') as f:
            reports.append(json.load(f))
    hidden_ci = confidence_interval([r['hidden_gain'] for r in reports])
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
        'pilot_gate_established': not gate_reasons,
        # Pilot-suite evidence only; the global RSI flag stays False.
        'rsi_established': False,
        'claim': 'PILOT_RSI_EVIDENCE_GATE_ONLY',
        'reasons': gate_reasons,
        'measured_ready_seeds': measured_ready,
        'hidden_gain_ci': hidden_ci,
        'advantage_over_baseline_ci': baseline_ci,
    }
    summary = {'seeds': seeds, 'runs': reports, 'rsi_established': False, 'pilot_rsi_gate': pilot_gate,
               'hidden_gain_ci': confidence_interval([r['hidden_gain'] for r in reports]),
               'advantage_over_baseline_ci': confidence_interval(
                   [r['advantage_over_baseline'] for r in reports]),
               'meta_trend_slope_ci': confidence_interval(
                   [r['meta_advantage_trend_slope'] for r in reports
                    if r.get('meta_advantage_trend_slope') is not None])}
    atomic_json(os.path.join(root, 'aggregate_metrics.json'), summary)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(seeds, [r['hidden_gain'] for r in reports], 'o-', label='adaptive minus initial')
    ax.plot(seeds, [r['advantage_over_baseline'] for r in reports], 's-',
            label='adaptive minus fixed baseline')
    ax.axhline(0, color='black', linewidth=.8)
    ax.set(xlabel='Independent run seed', ylabel='Hidden accuracy difference',
           title='Independent reasoning runs')
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(root, 'rsi_progress.png'), dpi=150)
    plt.close(fig)
    return summary


def run(state_root):
    import torch
    from datasets import Dataset
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    import torch.distributed as dist
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group('nccl')
    device = torch.device('cuda', local_rank)
    variant = twil_variant()
    model_id, source_kwargs = twil_source(variant=variant)
    if not torch.cuda.is_available():
        raise RuntimeError('Full-weight training requires CUDA')
    try:
        config = AutoConfig.from_pretrained(model_id, **source_kwargs)
        from accelerate import init_empty_weights
        with init_empty_weights():
            empty = AutoModelForCausalLM.from_config(config)
    except (ValueError, KeyError, ImportError) as exc:
        raise RuntimeError('TwIL requires a Transformers release supporting Granite 4.2. '
                           'Check the installed Transformers and Accelerate versions.') from exc
    model_revision = getattr(config, '_commit_hash', None)
    count = sum(p.numel() for p in empty.parameters())
    del empty
    free, _ = torch.cuda.mem_get_info(local_rank)
    # FP32 Adafactor stores factored second moments for matrices and no
    # first moments. Leave headroom for activations and optimizer temporaries.
    optimizer = os.environ.get('AIRA_FULL_OPTIMIZER', 'adafactor').lower()
    if optimizer not in ('adafactor', 'adamw_torch'):
        raise ValueError('AIRA_FULL_OPTIMIZER must be adafactor or adamw_torch')
    # FSDP exposes local 1D parameter shards, so Adafactor may allocate
    # unfactored second moments. Budget for weights, gradients and moments.
    required = training_budget(count, world, optimizer)
    capability = torch.cuda.get_device_capability(local_rank)
    use_tf32 = capability[0] >= 8
    print('Rank:', rank, '| GPU:', torch.cuda.get_device_name(local_rank),
          '| optimizer:', optimizer, '| world size:', world,
          '| free GiB:', round(free / 2**30, 1),
          '| estimated required GiB:', round(required / 2**30, 1), flush=True)
    enough = torch.tensor(int(free >= required), device=device)
    if distributed:
        dist.all_reduce(enough, op=dist.ReduceOp.MIN)
    if not enough.item():
        raise RuntimeError('Estimated full training budget is %.1f GiB per GPU; '
                           'this GPU has only %.1f GiB free.' %
                           (required / 2**30, free / 2**30))
    revision_args = {'revision': model_revision} if model_revision else {}
    hub_args = dict(source_kwargs)
    hub_args.update(revision_args)
    tokenizer = AutoTokenizer.from_pretrained(model_id, **hub_args)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype_arg = ('dtype' if int(transformers.__version__.split('.')[0]) >= 5
                 else 'torch_dtype')
    model = AutoModelForCausalLM.from_pretrained(model_id, **{dtype_arg: torch.float32},
                                                low_cpu_mem_usage=True, **hub_args)
    import inspect
    forward_params = inspect.signature(model.forward).parameters
    forward_options = {'logits_to_keep': 1} if 'logits_to_keep' in forward_params else {}
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    stop_ids.add(tokenizer.eos_token_id)
    stop_ids.discard(None)
    for p in model.parameters():
        p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    if distributed:
        from functools import partial
        from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
            MixedPrecision, ShardingStrategy)
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        # Wrap decoder blocks only, keeping shared embeddings and lm_head at the root.
        decoder_layer_cls = type(model.model.layers[0])
        compute_dtype = torch.bfloat16 if capability[0] >= 8 else torch.float16
        model = FSDP(model, device_id=device, use_orig_params=True,
                     sharding_strategy=ShardingStrategy.FULL_SHARD,
                     auto_wrap_policy=partial(transformer_auto_wrap_policy,
                                              transformer_layer_cls={decoder_layer_cls}),
                     mixed_precision=MixedPrecision(param_dtype=compute_dtype,
                                                    reduce_dtype=torch.float32,
                                                    buffer_dtype=compute_dtype),
                     limit_all_gathers=True)
    else:
        model = model.to(device)
    run_seed = int(os.environ.get('AIRA_RSI_SEED', '42'))
    root = os.path.join(state_root, 'finetune', 'full_weights_rsi', 'seed_%d' % run_seed)
    os.makedirs(root, exist_ok=True)

    def generate(prompt, sample=False):
        model.eval()
        rendered = chat_prompt(tokenizer, prompt)
        inputs = tokenizer(rendered, add_special_tokens=False, return_tensors='pt').to(device)
        if distributed:
            # Every rank participates in each FSDP forward. Rank zero selects
            # the next token and broadcasts it to keep the ranks in sync.
            ids = inputs.input_ids
            generated = []
            with torch.no_grad():
                for _ in range(768 if sample else 256):
                    logits = model(input_ids=ids, use_cache=False,
                                   **forward_options).logits[:, -1].float()
                    token = torch.empty((1, 1), dtype=torch.long, device=device)
                    if rank == 0:
                        if sample:
                            probs = torch.softmax(logits / 0.8, dim=-1)
                            token.copy_(torch.multinomial(probs, 1))
                        else:
                            token.copy_(logits.argmax(dim=-1, keepdim=True))
                    dist.broadcast(token, src=0)
                    generated.append(token.item())
                    ids = torch.cat((ids, token), dim=1)
                    if token.item() in stop_ids:
                        break
            return tokenizer.decode(generated, skip_special_tokens=True)
        with torch.no_grad():
            options = {'do_sample': True, 'temperature': 0.8, 'top_p': 0.9} if sample else {'do_sample': False}
            output = model.generate(**inputs, max_new_tokens=768 if sample else 256,
                                    pad_token_id=tokenizer.pad_token_id, **options)
        return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def task_prompt(task):
        family = task['family']
        if family == 'math':
            question = 'Calculate %s.' % task['expression']
        elif family == 'algebra':
            question = 'Solve %d*x + (%d) = %d for integer x.' % (task['a'], task['b'], task['c'])
        elif family == 'logic':
            question = ('Order %s using these before constraints %s. '
                        'Which name is at zero based position %d?' %
                        (task['names'], task['before'], task['query']))
        elif family == 'quadratic':
            return ('Solve %d*x*x + (%d)*x + (%d) = 0 for integer roots. '
                    'Return only JSON {"roots": [smallest, largest]}.' %
                    (task['a'], task['b'], task['c']))
        elif family == 'system':
            a, b, c, d, e, f = (task[k] for k in 'abcdef')
            return ('Solve the integer system %d*x+(%d)*y=%d and %d*x+(%d)*y=%d. '
                    'Return only JSON {"solution": [x,y]}.' % (a,b,c,d,e,f))
        elif family == 'counting':
            return ('On a %d by %d grid, count paths from (0,0) to (%d,%d) moving '
                    'only right or down, avoiding blocked cells %s. Return JSON '
                    '{"answer": integer}.' % (task['rows'], task['cols'],
                    task['rows']-1, task['cols']-1, task['blocked']))
        elif family == 'modular':
            return ('Compute %d to the power %d modulo %d. Return JSON '
                    '{"answer": integer}.' % (task['base'], task['exponent'], task['modulus']))
        elif family == 'identity':
            return ('Show the polynomial identity %s = %s. Return only JSON '
                    '{"steps": ["first expression", "...", "last expression"]}. '
                    'Use x, integer literals, +, -, * and parentheses. Each step '
                    'must equal the same polynomial.' % (task['left'], task['right']))
        elif family == 'code':
            return ('Write Python def solve(xs, k): for this task. First add %d to '
                    'each element of xs, then %s. Return only JSON {"code": "source"}. '
                    'Allowed Python includes integer arithmetic, lists, for, if, return, '
                    'indexing, append, range, len, sum, min, max, abs, sorted. '
                    'No imports or other functions.' %
                    (task['variant'], CODE_DESCRIPTIONS[task['kind']]))
        else:
            return ('Construct an ascending sorting network for %d wires using at most %d '
                    'comparators. Return only JSON {"comparators": [[i,j], ...]} '
                    'with zero based indices i<j.' % (task['n'], task['limit']))
        return question + ' Return only JSON {"answer": value}.'

    def creation_prompt(level, n):
        return ('''Create %d distinct challenging reasoning tasks at difficulty level %s.
Return only JSON {"tasks": [task, ...]}. Use these task schemas:
{"family":"math", "expression":"(2+3)*4"}
{"family":"algebra", "a":2, "b":3, "c":11} for a*x+b=c with integer x.
{"family":"logic", "names":["A","B","C"], "before":[["A","B"],["B","C"]], "query":1}
for a unique ordering and zero based query position.
{"family":"algorithm", "n":5, "limit":9} for a sorting network on 3 to 8 wires.
{"family":"quadratic", "a":1, "b":-5, "c":6} for two distinct integer roots.
{"family":"system", "a":1,"b":1,"c":3,"d":1,"e":-1,"f":1} for a*x+b*y=c and d*x+e*y=f.
{"family":"identity", "left":"(x+2)*(x+3)", "right":"x*x+5*x+6"} for a true polynomial identity.
{"family":"code", "kind":"prefix", "variant":1} for a function exercise.
Code kinds for training: prefix, rotate, unique, count. Variant is an integer 0 to 3
and shifts each input element before the specified operation.
Use only integer arithmetic with +, -, *, parentheses and literals 0 to 99.
Use names A through H and 3 to 5 names. Keep algebra coefficients and constants within 100.
Use feasible comparator limits. Mix families and increase complexity with level.'''
                % (n, level))

    last_proposal_diag = {}

    def propose(level, n, diagnostic=False):
        raw_text = generate(creation_prompt(level, n), True)
        obj = json_object(raw_text)
        tasks = []
        raw_tasks = obj.get('tasks')
        if diagnostic:
            last_proposal_diag.clear()
            last_proposal_diag.update(json_object=bool(obj),
                tasks_list=isinstance(raw_tasks, list),
                raw_count=len(raw_tasks) if isinstance(raw_tasks, list) else 0,
                invalid=0, filtered=0)
        if not isinstance(raw_tasks, list):
            return []
        levels = json.loads(level) if isinstance(level, str) else {}
        max_level = {'math': 6, 'algebra': 2, 'logic': 5, 'algorithm': 6,
                     'identity': 6, 'quadratic': 4, 'system': 5, 'code': 3}
        for raw in raw_tasks[:n]:
            try:
                item = checked_task(raw)
                if item[0]['family'] not in max_level:
                    if diagnostic: last_proposal_diag['filtered'] += 1
                    continue
                if item[0]['family'] == 'code' and item[0]['kind'] not in TRAIN_CODE_KINDS:
                    if diagnostic: last_proposal_diag['filtered'] += 1
                    continue
                family = item[0]['family']
                if levels and difficulty(item[0]) < min(max_level[family], max(1, levels[family] - 1)):
                    if diagnostic: last_proposal_diag['filtered'] += 1
                    continue
                tasks.append(item)
            except (ValueError, SyntaxError, TypeError, RecursionError):
                if diagnostic: last_proposal_diag['invalid'] += 1
                continue
        unique = list({item[2]: item for item in tasks}.values())
        if diagnostic:
            last_proposal_diag['unique_valid'] = len(unique)
        return unique

    def solve(tasks, test_seed=711):
        import time
        results = []
        started = time.monotonic()
        for task, reference, key in tasks:
            answer = json_object(generate(task_prompt(task)))
            ok = (extension_valid(task, reference, answer, test_seed)
                  if task['family'] == 'code' else answer_valid(task, reference, answer))
            results.append((task, answer, key, ok))
            if rank == 0 and (len(results) % 8 == 0 or len(results) == len(tasks)):
                print('Evaluation:', len(results), '/', len(tasks),
                      '| correct:', sum(r[3] for r in results),
                      '| seconds:', round(time.monotonic() - started, 1), flush=True)
        return results

    # Fixed, disjoint evaluation suites cover every reasoning family.
    validation = combined_suite(101, 4, 3)
    meta_validation = combined_suite(303, 4, 4, (t[2] for t in validation),
                                     CODE_KINDS[4:6])
    hidden = combined_suite(202, 4, 5, (t[2] for t in validation + meta_validation),
                            CODE_KINDS[6:]) + out_of_distribution_suite(909, 8)
    policy_validation = combined_suite(707, 4, 2,
        (t[2] for t in validation + meta_validation + hidden))
    excluded = {t[2] for t in validation + meta_validation + hidden + policy_validation}
    seen = set(excluded)

    def score_report(tasks):
        rows = solve(tasks, test_seed=9711)
        by_family = {}
        for family in ('math', 'algebra', 'logic', 'algorithm', 'identity', 'quadratic', 'system', 'code', 'counting', 'modular'):
            group = [row for row in rows if row[0]['family'] == family]
            by_family[family] = sum(row[3] for row in group) / len(group) if group else None
        return {'accuracy': sum(row[3] for row in rows) / len(rows) if rows else 0.0,
                'by_family': by_family}

    def score(tasks):
        return score_report(tasks)['accuracy']

    def encode(prompt, completion):
        head = tokenizer(chat_prompt(tokenizer, prompt), add_special_tokens=False)['input_ids']
        tail = tokenizer(completion + (tokenizer.eos_token or ''), add_special_tokens=False)['input_ids']
        return {'input_ids': head + tail, 'labels': [-100] * len(head) + tail}

    def collate(rows):
        width = max(len(r['input_ids']) for r in rows)
        ids, labels, masks = [], [], []
        for r in rows:
            gap = width - len(r['input_ids'])
            ids.append(r['input_ids'] + [tokenizer.pad_token_id] * gap)
            labels.append(r['labels'] + [-100] * gap)
            masks.append(r.get('attention_mask', [1] * len(r['input_ids'])) + [0] * gap)
        return {k: torch.tensor(v) for k, v in
                [('input_ids', ids), ('labels', labels), ('attention_mask', masks)]}

    # Bootstrap output formats using independently generated development tasks.
    # Exclude all evaluation tasks and keep only verifiable reference answers.
    seed_tasks = combined_suite(404, 4, 1, excluded)
    seed_examples = []
    for task, reference, key in seed_tasks:
        target = reference
        if task['family'] == 'algorithm':
            target = {'comparators': [list(pair) for pair in sorting_seed(task['n'])]}
        elif task['family'] == 'identity':
            target = {'steps': [task['left'], task['right']]}
        elif task['family'] == 'quadratic':
            target = {'roots': reference['roots']}
        elif task['family'] == 'code':
            target = {'code': seed_program(task['kind'], task['variant'])}
        if answer_valid(task, reference, target):
            seed_examples.append(encode(task_prompt(task), json.dumps(target)))

    # AIRA_VERIFIED_BOOTSTRAP_V1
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

    # AIRA_EXPANSION_TRAIN_V1
    use_web = os.environ.get("AIRA_EXPAND_WEB", "0") == "1"
    payload = [None]
    if rank == 0:
        try:
            payload[0] = {"items": expanded_math_tasks(seen, use_web=use_web)}
        except Exception as exc:
            if use_web:
                print("Web import unavailable; using synthetic tasks:", type(exc).__name__, flush=True)
                try:
                    payload[0] = {"items": expanded_math_tasks(seen, use_web=False)}
                except Exception as fallback_exc:
                    payload[0] = {"error": str(fallback_exc)}
            else:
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

    if not seed_examples:
        raise RuntimeError('No valid development seed examples')

    def train(examples, lr, trial_seed=None):
        train_seed = 31415 + run_seed if trial_seed is None else int(trial_seed)
        torch.manual_seed(train_seed)
        if distributed:
            from torch.utils.data import DataLoader, DistributedSampler
            dataset = Dataset.from_list(examples)
            sampler = DistributedSampler(dataset, num_replicas=world, rank=rank,
                                         shuffle=True, seed=train_seed)
            loader = DataLoader(dataset, batch_size=1, sampler=sampler, collate_fn=collate)
            if optimizer == 'adafactor':
                from transformers.optimization import Adafactor
                opt = Adafactor(model.parameters(), lr=lr, relative_step=False,
                                scale_parameter=False, warmup_init=False)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
            scaler = ShardedGradScaler(enabled=compute_dtype == torch.float16)
            model.train()
            for step, batch in enumerate(loader, 1):
                batch = {key: value.to(device) for key, value in batch.items()}
                opt.zero_grad(set_to_none=True)
                loss = model(**batch).loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if rank == 0 and (step == 1 or step % 100 == 0 or step == len(loader)):
                    print('Training step:', step, '/', len(loader),
                          '| loss:', round(loss.detach().float().item(), 5), flush=True)
            opt.zero_grad(set_to_none=True)
            del opt, loader
            model.eval()
            torch.cuda.empty_cache()
            return
        from transformers import Trainer, TrainingArguments
        args = TrainingArguments(output_dir=os.path.join(root, 'trainer'),
            per_device_train_batch_size=1, gradient_accumulation_steps=4,
            num_train_epochs=1, learning_rate=lr, fp16=False, bf16=False,
            tf32=use_tf32, optim=optimizer, seed=train_seed, data_seed=train_seed,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            save_strategy='no', report_to=[], remove_unused_columns=False)
        Trainer(model=model, args=args, train_dataset=Dataset.from_list(examples),
                data_collator=collate).train()
        model.eval()

    def grpo_update(task_items, lr, rollout_seed):
        """Clipped group-relative policy gradients on independently verified answers."""
        import contextlib
        import torch.nn.functional as F

        @contextlib.contextmanager
        def no_dropout():
            changed = []
            names = ('attention_dropout', 'hidden_dropout', 'residual_dropout',
                     'embedding_dropout', 'dropout', 'resid_pdrop', 'embd_pdrop')
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    changed.append((module, 'p', module.p))
                    module.p = 0.0
                for name in names:
                    value = getattr(module, name, None)
                    if isinstance(value, float) and value:
                        changed.append((module, name, value))
                        setattr(module, name, 0.0)
            try:
                yield
            finally:
                for obj, name, value in reversed(changed):
                    setattr(obj, name, value)
                model.eval()

        torch.manual_seed(rollout_seed)
        groups = []
        report = {'method': 'clipped_grpo', 'reference_kl_beta': 0.0,
                  'groups': 0, 'informative_groups': 0, 'rollouts': 0,
                  'correct': 0, 'optimizer_steps': 0}
        with no_dropout():
            model.eval()
            with torch.no_grad():
                for task, reference, key in task_items:
                    prompt = tokenizer(chat_prompt(tokenizer, task_prompt(task)),
                                       add_special_tokens=False, return_tensors='pt')
                    prompt_ids = prompt.input_ids.to(device)
                    ids = prompt_ids.repeat(grpo_group_size, 1)
                    active = torch.ones(grpo_group_size, dtype=torch.bool, device=device)
                    tokens, old_logps, masks = [], [], []
                    for _ in range(grpo_max_tokens):
                        logits = model(input_ids=ids, use_cache=False,
                                       **forward_options).logits[:, -1].float()
                        logps = F.log_softmax(logits, dim=-1)
                        if not torch.isfinite(logps).all().item():
                            raise RuntimeError('Non-finite GRPO rollout logits.')
                        token = torch.empty((grpo_group_size, 1), dtype=torch.long, device=device)
                        if rank == 0:
                            token.copy_(torch.multinomial(logps.exp(), 1))
                            token[~active] = tokenizer.pad_token_id
                        if distributed:
                            dist.broadcast(token, src=0)
                        tokens.append(token)
                        old_logps.append(logps.gather(1, token).squeeze(1))
                        masks.append(active.clone())
                        ids = torch.cat((ids, token), dim=1)
                        ended = torch.zeros_like(active)
                        for stop_id in stop_ids:
                            ended |= token.squeeze(1).eq(stop_id)
                        active &= ~ended
                        if not active.any().item():
                            break
                    completion_ids = torch.cat(tokens, dim=1)
                    old = torch.stack(old_logps, dim=1).detach()
                    mask = torch.stack(masks, dim=1)
                    del logits, logps
                    rewards = []
                    if rank == 0:
                        for i in range(grpo_group_size):
                            text = tokenizer.decode(completion_ids[i][mask[i]].tolist(),
                                                    skip_special_tokens=True)
                            answer = json_object(text)
                            correct = (extension_valid(task, reference, answer, 9711)
                                       if task['family'] == 'code'
                                       else answer_valid(task, reference, answer))
                            rewards.append(float(correct))
                    reward_tensor = torch.zeros(grpo_group_size, device=device)
                    if rank == 0:
                        reward_tensor.copy_(torch.tensor(rewards, device=device))
                    if distributed:
                        dist.broadcast(reward_tensor, src=0)
                    rewards = reward_tensor.tolist()
                    advantages = normalized_group_rewards(rewards)
                    report['groups'] += 1
                    report['rollouts'] += len(rewards)
                    report['correct'] += int(sum(rewards))
                    if any(advantages):
                        report['informative_groups'] += 1
                        groups.append((prompt_ids, completion_ids, old, mask, advantages))

            if not groups:
                if rank == 0:
                    print('GRPO:', report, '| no reward variation; no RL update', flush=True)
                return report

            if optimizer == 'adafactor':
                from transformers.optimization import Adafactor
                opt = Adafactor(model.parameters(), lr=lr, relative_step=False,
                                scale_parameter=False, warmup_init=False)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
            if distributed:
                from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
                scaler = ShardedGradScaler(enabled=compute_dtype == torch.float16)
            else:
                scaler = torch.amp.GradScaler('cuda', enabled=False)
            model.train()
            for prompt_ids, completion_ids, old, mask, advantages in groups:
                length = completion_ids.shape[1]
                for _epoch in range(grpo_epochs):
                    opt.zero_grad(set_to_none=True)
                    for i, advantage in enumerate(advantages):
                        full = torch.cat((prompt_ids, completion_ids[i:i+1]), dim=1)
                        attention = torch.cat((torch.ones_like(prompt_ids),
                                               mask[i:i+1, :-1].long()), dim=1)
                        options = {'logits_to_keep': length} if forward_options else {}
                        logits = model(input_ids=full[:, :-1], attention_mask=attention,
                                       use_cache=False, **options).logits[:, -length:].float()
                        current = F.log_softmax(logits, dim=-1).gather(
                            -1, completion_ids[i:i+1].unsqueeze(-1)).squeeze(-1)
                        ratio = (current - old[i:i+1]).clamp(-20, 20).exp()
                        clipped = ratio.clamp(1 - grpo_clip, 1 + grpo_clip)
                        objective = torch.minimum(ratio * advantage, clipped * advantage)
                        valid = mask[i:i+1].float()
                        loss = -(objective * valid).sum() / valid.sum().clamp_min(1)
                        loss = loss / grpo_group_size
                        scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    if distributed:
                        model.clip_grad_norm_(1.0)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        report['optimizer_steps'] += 1
            opt.zero_grad(set_to_none=True)
            del opt
        if rank == 0:
            print('GRPO:', report, flush=True)
        return report

    def snapshot(path):
        if distributed:
            from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                StateDictType, FullStateDictConfig)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                      FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
                state = model.state_dict()
            if rank == 0:
                os.makedirs(path, exist_ok=True)
                torch.save(state, os.path.join(path, 'full_state.pt'))
                tokenizer.save_pretrained(path)
                model.module.config.save_pretrained(path)
            dist.barrier()
            return
        model.save_pretrained(path, safe_serialization=True)
        tokenizer.save_pretrained(path)

    def restore(path):
        if distributed:
            from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                StateDictType, FullStateDictConfig)
            state = torch.load(os.path.join(path, 'full_state.pt'), map_location='cpu',
                               mmap=True, weights_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                      FullStateDictConfig(offload_to_cpu=True, rank0_only=False)):
                model.load_state_dict(state, strict=True)
            del state
            dist.barrier()
            return
        # Load one shard at a time to avoid holding a second GPU model.
        from safetensors.torch import load_file
        index = os.path.join(path, 'model.safetensors.index.json')
        if os.path.exists(index):
            with open(index, encoding='utf-8') as f:
                files = sorted(set(json.load(f)['weight_map'].values()))
        else:
            files = ['model.safetensors']
        for file in files:
            model.load_state_dict(load_file(os.path.join(path, file)), strict=False)

    initial_path = os.path.join(root, 'initial')
    resume_path = os.path.join(root, 'resume_state.json')
    resume_enabled = os.environ.get('AIRA_RSI_RESUME', '1').lower() in ('1', 'true', 'yes', 'on')
    generations = max(2, min(10, int(os.environ.get('AIRA_RSI_WEIGHT_GENERATIONS', '6'))))
    import rsi_reasoning_ext
    code_hash = hashlib.sha256()
    for source_path in (__file__, rsi_reasoning_ext.__file__):
        with open(source_path, 'rb') as source_file:
            code_hash.update(source_file.read())
    meta_trials = max(2, min(5, int(os.environ.get('AIRA_META_TRIALS', '3'))))
    warmup_examples = int(os.environ.get('AIRA_WARMUP_EXAMPLES', '256'))
    warmup_lr = float(os.environ.get('AIRA_WARMUP_LR', '0.00001'))
    proposal_attempts = int(os.environ.get('AIRA_PROPOSAL_ATTEMPTS', '3'))
    replay_cap = int(os.environ.get('AIRA_REPLAY_CAP', '128'))
    grpo_enabled = os.environ.get('AIRA_ENABLE_GRPO', '1').lower() in ('1', 'true', 'yes', 'on')
    grpo_group_size = int(os.environ.get('AIRA_GRPO_GROUP_SIZE', '4'))
    grpo_epochs = int(os.environ.get('AIRA_GRPO_EPOCHS', '2'))
    grpo_task_count = int(os.environ.get('AIRA_GRPO_TASKS', '2'))
    grpo_max_tokens = int(os.environ.get('AIRA_GRPO_MAX_TOKENS', '128'))
    grpo_clip = 0.2
    grpo_lr_scale = float(os.environ.get('AIRA_GRPO_LR_SCALE', '0.1'))
    if not 0 <= warmup_examples <= 2048 or not 1e-7 <= warmup_lr <= 1e-4:
        raise ValueError('Warm-up requires 0-2048 examples and LR between 1e-7 and 1e-4.')
    if not 1 <= proposal_attempts <= 5 or not 1 <= replay_cap <= 2048:
        raise ValueError('Proposal attempts must be 1-5 and replay cap 1-2048.')
    if not (2 <= grpo_group_size <= 8 and 1 <= grpo_epochs <= 3 and
            1 <= grpo_task_count <= 8 and 16 <= grpo_max_tokens <= 256
            and 0 < grpo_lr_scale <= 1):
        raise ValueError('Invalid GRPO settings. Group 2-8, epochs 1-3, tasks 1-8, tokens 16-256, LR scale (0,1].')
    signature = {'version': 10, 'code_sha256': code_hash.hexdigest(),
                 'model': model_id, 'model_revision': model_revision,
                 'variant': variant or 'balanced',
                 'seed': run_seed, 'world': world, 'torch': torch.__version__,
                 'warmup_examples': warmup_examples, 'warmup_lr': warmup_lr,
                 'proposal_attempts': proposal_attempts, 'replay_cap': replay_cap,
                 'grpo': {'enabled': grpo_enabled, 'group_size': grpo_group_size,
                          'epochs': grpo_epochs, 'tasks': grpo_task_count,
                          'max_tokens': grpo_max_tokens, 'clip': grpo_clip, 'lr_scale': grpo_lr_scale, 'beta': 0.0},
                 'optimizer': optimizer, 'arm_mode': os.environ.get('AIRA_RSI_ARM_MODE', 'explore').lower(), 'generations': generations, 'meta_trials': meta_trials, 'expand_web': os.environ.get('AIRA_EXPAND_WEB', '0'),
                 'expanded_data_sha256': hashlib.sha256(
                     json.dumps(expanded, sort_keys=True).encode()).hexdigest()}
    warmup_path = os.path.join(root, 'warmup_promoted')
    saved = None
    if resume_enabled and os.path.exists(resume_path):
        with open(resume_path, encoding='utf-8') as f: saved = json.load(f)
        if saved.get('signature') != signature:
            raise RuntimeError('Resume configuration changed. Use a new STATE_ROOT or seed.')
        restore(os.path.join(root, 'resume_slot_%d' % saved['slot']))
        history = saved['history']
        initial_report = saved['initial_report']
        warmup_report = saved['warmup_report']
        current_report = saved['current_report']
        policy_score = saved['policy_score']
    else:
        snapshot(initial_path)
        history = []
        initial_report = score_report(validation)
        policy_score = score(policy_validation)
        current_report = initial_report
        warmup_report = {'accepted': False, 'examples': 0, 'status': 'skipped',
                         'validation_before': initial_report['accuracy'],
                         'policy_before': policy_score}
        if warmup_examples:
            sample = random.Random(run_seed + 123456).sample(
                seed_examples, min(warmup_examples, len(seed_examples)))
            train(sample, warmup_lr, trial_seed=run_seed + 123456)
            candidate = score_report(validation)
            candidate_policy = score(policy_validation)
            keep = (candidate['accuracy'] > initial_report['accuracy']
                    and candidate_policy >= policy_score)
            warmup_report.update(status='measured', accepted=keep, examples=len(sample),
                                 learning_rate=warmup_lr,
                                 validation_candidate=candidate['accuracy'],
                                 validation_by_family=candidate['by_family'],
                                 policy_candidate=candidate_policy)
            if keep:
                current_report = candidate
                policy_score = candidate_policy
                snapshot(warmup_path)
            else:
                restore(initial_path)
        if rank == 0:
            print('Supervised warm-up:', warmup_report, flush=True)
    initial = initial_report['accuracy']
    start_validation = (warmup_report['validation_candidate']
                        if warmup_report['accepted'] else initial)
    start_by_family = (warmup_report['validation_by_family']
                       if warmup_report['accepted'] else initial_report['by_family'])
    control_start_path = warmup_path if warmup_report['accepted'] else initial_path
    def editor_tasks(seed):
        # Match sampling randomness across the old and new task generators.
        with torch.random.fork_rng(devices=[local_rank]):
            torch.manual_seed(seed)
            return [t for t in propose(4, 4) if t[2] not in excluded]

    def matched_examples(old_rows, new_rows):
        old = [encode(task_prompt(r[0]), json.dumps(r[1])) for r in old_rows]
        new = [encode(task_prompt(r[0]), json.dumps(r[1])) for r in new_rows]
        for left, right in zip(old, new):
            width = max(len(left['input_ids']), len(right['input_ids']))
            for example in (left, right):
                size = len(example['input_ids'])
                gap = width - size
                example['attention_mask'] = [1] * size + [0] * gap
                example['input_ids'] += [tokenizer.pad_token_id] * gap
                example['labels'] += [-100] * gap
        return old, new

    def editor_comparison(old_trials, new_trials, start_path):
        # Each pair starts from the same promoted solver, uses the same
        # training seed, and matches examples and padded sequence lengths.
        base_rows = solve(meta_validation, test_seed=9711)
        baseline = sum(r[3] for r in base_rows) / len(base_rows)
        trials, differences = [], []
        try:
            for index, (old_tasks, new_tasks) in enumerate(zip(old_trials, new_trials)):
                trial_seed = 900000 + run_seed * 1000 + index
                old_rows = [r for r in solve([t for t in old_tasks if t[2] not in seen]) if r[3]]
                new_rows = [r for r in solve([t for t in new_tasks if t[2] not in seen]) if r[3]]
                shuffle = random.Random(trial_seed)
                shuffle.shuffle(old_rows); shuffle.shuffle(new_rows)
                size = min(len(old_rows), len(new_rows))
                if not size:
                    trials.append({'trial': index, 'status': 'insufficient_verified_examples',
                                   'old_proposed': len(old_tasks), 'new_proposed': len(new_tasks),
                                   'old_verified': len(old_rows), 'new_verified': len(new_rows)})
                    continue
                old_examples, new_examples = matched_examples(old_rows[:size], new_rows[:size])
                results = []
                for examples in (old_examples, new_examples):
                    restore(start_path)
                    train(examples, 2.5e-6, trial_seed=trial_seed)
                    results.append(solve(meta_validation, test_seed=9711))
                delta = [int(n[3]) - int(o[3]) for o, n in zip(*results)]
                differences.append(delta)
                old_score = sum(r[3] for r in results[0]) / len(base_rows)
                new_score = sum(r[3] for r in results[1]) / len(base_rows)
                trials.append({'trial': index, 'status': 'measured', 'paired_examples': size,
                    'old_proposed': len(old_tasks), 'new_proposed': len(new_tasks),
                    'old_verified': len(old_rows), 'new_verified': len(new_rows),
                    'old_score': old_score, 'new_score': new_score,
                    'old_gain': old_score - baseline, 'new_gain': new_score - baseline,
                    'advantage': new_score - old_score})
        finally:
            restore(start_path)
        interval = paired_trial_interval(differences, seed=run_seed)
        measured = len(differences)
        status = 'measured' if measured >= 2 else 'insufficient_trials'
        return {'status': status, 'trials': trials, 'paired_trials': measured,
                'baseline_score': baseline, 'interval': interval,
                'advantage': interval['mean'],
                'evidence': ('positive_signal' if measured == meta_trials and measured >= 3 and interval['low'] is not None
                             and interval['low'] > 0 else 'inconclusive')}

    families = ('math', 'algebra', 'logic', 'algorithm', 'identity', 'quadratic', 'system', 'code')
    curriculum = {family: 2 for family in families}
    arm_mode = os.environ.get('AIRA_RSI_ARM_MODE', 'explore').lower()
    arms = ([(1e-6, 1.0)] * 3 if arm_mode == 'low'
            else [(1e-6, 1.0), (2.5e-6, 0.5), (5e-6, 0.25)])
    arm_stats = [{'uses': 0, 'reward': 0.0} for _ in arms]
    training_budgets = []
    if saved:
        curriculum = saved['curriculum']
        arm_stats = saved['arm_stats']
        seen.update(saved['seen'])
        training_budgets = saved['training_budgets']
        policy_score = saved['policy_score']
    start_generation = saved['next_generation'] if saved else 0

    def commit(next_generation):
        # Alternate slots so an interrupted write leaves the prior checkpoint usable.
        slot = next_generation % 2
        snapshot(os.path.join(root, 'resume_slot_%d' % slot))
        if rank == 0:
            atomic_json(resume_path, {'signature': signature, 'slot': slot,
                'next_generation': next_generation, 'history': history,
                'initial_report': initial_report, 'warmup_report': warmup_report,
                'current_report': current_report, 'curriculum': curriculum,
                'arm_stats': arm_stats, 'seen': sorted(seen),
                'training_budgets': training_budgets, 'policy_score': policy_score})
        if distributed: dist.barrier()

    for generation in range(start_generation, generations):
        torch.manual_seed(run_seed * 10000 + generation)
        before_report = current_report
        before_score = before_report['accuracy']
        trial_seeds = [1000 + run_seed * 10000 + generation * 100 + t
                       for t in range(meta_trials)]
        task_level = json.dumps(curriculum, sort_keys=True)
        tasks, proposal_reports = [], []
        batch_keys = set(seen)
        for attempt in range(proposal_attempts):
            proposed = propose(task_level, 6, diagnostic=True)
            proposal_reports.append(dict(last_proposal_diag))
            for item in proposed:
                if item[2] not in batch_keys:
                    tasks.append(item)
                    batch_keys.add(item[2])
                if len(tasks) == 6:
                    break
            if len(tasks) == 6:
                break
        proposal_report = {'attempts': len(proposal_reports), 'new_unseen': len(tasks),
                           'attempt_details': proposal_reports}
        if rank == 0:
            print('Proposal diagnostics:', proposal_report, flush=True)
        solved = solve(tasks)
        for family in families:
            rows = [r for r in solved if r[0]['family'] == family]
            if rows:
                rate = sum(r[3] for r in rows) / len(rows)
                curriculum[family] = max(1, min(6, curriculum[family] +
                    (1 if rate >= .75 else -1 if rate <= .25 else 0)))
        examples = []
        corrected = 0
        for (task, answer, key, ok), (_, reference, _) in zip(solved, tasks):
            # Correct failed solutions using independently checked references.
            if ok:
                target = answer
            elif task['family'] == 'algorithm':
                target = {'comparators': [list(pair) for pair in sorting_seed(task['n'])]}
            elif task['family'] == 'identity':
                target = {'steps': [task['left'], task['right']]}
            elif task['family'] == 'code':
                target = {'code': seed_program(task['kind'], task['variant'])}
            else:
                target = reference
            valid = (extension_valid(task, reference, target, 9711)
                     if task['family'] == 'code' else answer_valid(task, reference, target))
            if valid:
                examples.append(encode(task_prompt(task), json.dumps(target)))
                corrected += int(not ok)
        verified_targets = len(examples)
        if verified_targets:
            examples.append(encode(creation_prompt(task_level, 6),
                                   json.dumps({'tasks': [r[0] for r in solved]})))
        seen.update(t[2] for t in tasks)
        if not verified_targets and not grpo_enabled:
            history.append({'generation': generation + 1, 'accepted': False,
                            'reason': 'no verified generated targets',
                            'validation_before': before_score, 'validation': before_score,
                            'validation_by_family': before_report['by_family'],
                            'tasks': len(tasks), 'solved': sum(r[3] for r in solved),
                            'proposal_diagnostics': proposal_report})
            commit(generation + 1)
            if rank == 0:
                print('Generation', generation + 1, 'skipped: no verified generated targets', flush=True)
            continue
        before_tasks = [editor_tasks(seed) for seed in trial_seeds]
        # Keep a full checkpoint on disk for rollback. Disk space is substantial.
        rollback = os.path.join(root, 'rollback')
        snapshot(rollback)
        unused = [i for i, stat in enumerate(arm_stats) if not stat['uses']]
        arm = (unused[0] if unused else max(range(len(arms)), key=lambda i:
               arm_stats[i]['reward'] / arm_stats[i]['uses'] +
               math.sqrt(2 * math.log(generation + 1) / arm_stats[i]['uses'])))
        lr, fraction = arms[arm]
        replay_rng = random.Random(run_seed * 10000 + generation)
        replay = (replay_rng.sample(seed_examples,
            max(1, round(min(replay_cap, len(seed_examples)) * fraction)))
            if verified_targets else [])
        batch_examples = replay + examples
        if batch_examples:
            train(batch_examples, lr)
            training_budgets.append([len(e['input_ids']) for e in batch_examples])
        grpo_report = {'status': 'disabled'}
        if grpo_enabled:
            # Prefer new model proposals. Supplement from training-only verified
            # tasks when the model cannot yet propose enough distinct tasks.
            rl_tasks = list(tasks[:grpo_task_count])
            rl_keys = {t[2] for t in rl_tasks}
            candidates = list(bootstrap_pool)
            random.Random(run_seed * 10000 + generation).shuffle(candidates)
            for item in candidates:
                if len(rl_tasks) >= grpo_task_count:
                    break
                if item[2] not in rl_keys:
                    rl_tasks.append(item)
                    rl_keys.add(item[2])
            grpo_report = grpo_update(rl_tasks, lr * grpo_lr_scale, run_seed * 10000 + generation + 500000)
            grpo_report['model_proposed_tasks'] = min(len(tasks), len(rl_tasks))
            grpo_report['training_pool_tasks'] = len(rl_tasks) - grpo_report['model_proposed_tasks']
            grpo_report['status'] = ('updated' if grpo_report['optimizer_steps']
                                     else 'no_update')
        after_report = score_report(validation)
        after_score = after_report['accuracy']
        candidate_policy_score = score(policy_validation)
        policy_gain = candidate_policy_score - policy_score
        accepted = (bool(batch_examples or grpo_report.get('optimizer_steps', 0))
                    and after_score > before_score and policy_gain >= 0)
        # Reward improvements on a separate policy suite and penalize cost.
        token_cost = sum(len(e['input_ids']) for e in batch_examples)
        policy_reward = max(-1.0, min(1.0, 4 * (policy_gain if accepted else min(0, policy_gain))
                                      - 0.01 * token_cost / 1000 - (0.02 if not accepted else 0)))
        arm_stats[arm]['uses'] += 1
        arm_stats[arm]['reward'] += policy_reward
        if accepted:
            policy_score = candidate_policy_score
            current_report = after_report
        editor_result = None
        if accepted:
            after_tasks = [editor_tasks(seed) for seed in trial_seeds]
            promoted = os.path.join(root, 'promoted')
            snapshot(promoted)
            editor_result = editor_comparison(before_tasks, after_tasks, promoted)
        else:
            restore(rollback)
        history.append({'generation': generation + 1, 'accepted': accepted,
                        'validation_before': before_score, 'validation_candidate': after_score,
                        'validation': after_score if accepted else before_score,
                        'validation_by_family': (after_report if accepted else before_report)['by_family'],
                        'tasks': len(tasks), 'solved': sum(r[3] for r in solved),
                        'verified_training_targets': verified_targets,
                        'oracle_corrected_targets': corrected,
                        'grpo': grpo_report,
                        'proposal_diagnostics': proposal_report,
                        'curriculum': dict(curriculum), 'strategy_arm': arm,
                        'learning_rate': lr, 'training_examples': len(batch_examples),
                        'policy_score': policy_score, 'candidate_policy_score': candidate_policy_score,
                        'policy_reward': policy_reward, 'training_tokens': token_cost,
                        'editor_comparison': editor_result})
        commit(generation + 1)
        if rank == 0:
            print('Generation', history[-1], flush=True)
            with open(os.path.join(root, 'metrics.json'), 'w', encoding='utf-8') as f:
                json.dump({'history': history, 'initial_validation': initial}, f, indent=2)
    # Hidden suite is used only once, after all promotion decisions.
    final = os.path.join(root, 'promoted')
    snapshot(final)
    # Both arms share the promoted warm-up. Core training counts are matched.
    restore(control_start_path)
    baseline_rng = random.Random(run_seed + 9000)
    for lengths in training_budgets:
        baseline_examples = []
        for length in lengths:
            example = baseline_rng.choice(seed_examples)
            ids, labels = example['input_ids'][-length:], example['labels'][-length:]
            padding = length - len(ids)
            baseline_examples.append({'input_ids': ids + [tokenizer.pad_token_id] * padding,
                'labels': labels + [-100] * padding,
                'attention_mask': [1] * len(ids) + [0] * padding})
        train(baseline_examples, 2.5e-6)
    baseline_hidden_report = score_report(hidden)
    restore(final)
    hidden_report = score_report(hidden)
    hidden_score = hidden_report['accuracy']
    restore(initial_path)
    initial_hidden_report = score_report(hidden)
    initial_hidden_score = initial_hidden_report['accuracy']
    restore(final)
    if distributed:
        if rank == 0:
            # Export a standard Hugging Face checkpoint alongside the
            # rollback state. This requires additional disk space.
            state = torch.load(os.path.join(final, 'full_state.pt'),
                               map_location='cpu', mmap=True, weights_only=True)
            model.module.save_pretrained(final, state_dict=state, safe_serialization=True)
            tokenizer.save_pretrained(final)
            del state
        dist.barrier()
    measured = [(r['generation'], r['editor_comparison']['advantage']) for r in history
                if (r.get('editor_comparison') or {}).get('status') == 'measured']
    slope = None
    if len(measured) >= 3:
        xbar = sum(x for x, _ in measured) / len(measured)
        ybar = sum(y for _, y in measured) / len(measured)
        slope = sum((x-xbar)*(y-ybar) for x,y in measured) / sum((x-xbar)**2 for x,_ in measured)
    report = {'history': history, 'initial_validation': initial,
              'supervised_warmup': warmup_report,
              'post_warmup_validation': start_validation,
              'grpo_totals': {
                  'rollouts': sum(r.get('grpo', {}).get('rollouts', 0) for r in history),
                  'optimizer_steps': sum(r.get('grpo', {}).get('optimizer_steps', 0) for r in history),
                  'informative_groups': sum(r.get('grpo', {}).get('informative_groups', 0) for r in history)},
              'strategy_statistics': arm_stats, 'final_policy_score': policy_score,
              'meta_advantage_trend_slope': slope, 'measured_meta_generations': len(measured),
              'initial_validation_by_family': initial_report['by_family'],
              'initial_hidden_score': initial_hidden_score,
              'final_hidden_score': hidden_score,
              'initial_hidden_by_family': initial_hidden_report['by_family'],
              'final_hidden_by_family': hidden_report['by_family'],
              'hidden_gain': hidden_score - initial_hidden_score,
              'fixed_baseline_hidden': baseline_hidden_report['accuracy'],
              'fixed_baseline_hidden_by_family': baseline_hidden_report['by_family'],
              'advantage_over_baseline': hidden_score - baseline_hidden_report['accuracy'],
              'core_training_examples': sum(map(len, training_budgets)),
              'core_training_tokens_padded': sum(map(sum, training_budgets)),
              'budget_note': 'SFT example counts and padded lengths matched. GRPO, meta trials and generation add compute; the control does not match their compute.',
              'rsi_established': False}
    if rank != 0:
        dist.barrier()
        return report
    with open(os.path.join(root, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    import matplotlib
    if distributed:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot([0] + [r['generation'] for r in history],
                 [start_validation] + [r['validation'] for r in history], marker='o')
    axes[0].set_title('Validation accuracy after warm-up')
    axes[0].set_xlabel('Generation')
    axes[0].set_ylim(0, 1)
    pairs = [r for r in history if (r.get('editor_comparison') or {}).get('status') == 'measured']
    if pairs:
        xs = [r['generation'] for r in pairs]
        ys = [r['editor_comparison']['advantage'] for r in pairs]
        axes[1].plot(xs, ys, marker='o', label='New editor minus old editor')
        lows = [r['editor_comparison']['interval']['low'] for r in pairs]
        highs = [r['editor_comparison']['interval']['high'] for r in pairs]
        if all(v is not None for v in lows + highs):
            axes[1].fill_between(xs, lows, highs, alpha=.2, label='Paired bootstrap 95% interval')
    axes[1].axhline(0, color='black', linewidth=0.8)
    axes[1].set_title('Future training advantage on meta validation')
    axes[1].set_xlabel('Generation')
    if pairs: axes[1].legend()
    for family in ('math', 'algebra', 'logic', 'algorithm', 'identity', 'quadratic', 'system', 'code'):
        rows = [r for r in history if 'validation_by_family' in r]
        axes[2].plot([0] + [r['generation'] for r in rows],
                     [start_by_family[family]] +
                     [r['validation_by_family'][family] for r in rows],
                     marker='o', label=family)
    axes[2].set_title('Validation accuracy by family')
    axes[2].set_xlabel('Generation')
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(root, 'rsi_progress.png'), dpi=150)
    plt.show()
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    rows = [r for r in history if 'strategy_arm' in r]
    xs = [r['generation'] for r in rows]
    axes[0].plot(xs, [r['policy_score'] for r in rows], 'o-', label='Promoted policy score')
    axes[0].plot(xs, [r['candidate_policy_score'] for r in rows], 's--', label='Candidate score')
    axes[0].set(title='Separate policy evaluation', xlabel='Generation', ylabel='Accuracy', ylim=(0, 1))
    axes[0].legend()
    axes[1].step(xs, [r['strategy_arm'] for r in rows], where='mid', marker='o')
    axes[1].set(title='Selected training strategy', xlabel='Generation',
                yticks=[0, 1, 2], yticklabels=['Low LR / full replay', 'Medium LR / half replay',
                                             'High LR / quarter replay'])
    fig.tight_layout()
    fig.savefig(os.path.join(root, 'strategy_progress.png'), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    rl_rows = [(r['generation'], r['grpo']) for r in history if 'grpo' in r]
    ax.plot([g for g, _ in rl_rows],
            [v.get('correct', 0) / v['rollouts'] if v.get('rollouts') else float('nan')
             for _, v in rl_rows], 'o-', label='Verified rollout fraction')
    ax.set(title='GRPO candidate rollouts', xlabel='Generation', ylabel='Fraction correct', ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(root, 'grpo_progress.png'), dpi=150)
    plt.close(fig)
    if distributed:
        dist.barrier()
    return report


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use launch(state_root) or --worker STATE_ROOT')
    try:
        run(sys.argv[2])
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
