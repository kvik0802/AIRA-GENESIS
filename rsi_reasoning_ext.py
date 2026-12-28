"""Bounded reasoning tasks and a restricted interpreter for algorithm exercises."""
import ast
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys


def polynomial(text):
    """Exact coefficients in ascending order for a small polynomial in x."""
    if not isinstance(text, str) or len(text) > 160:
        raise ValueError('invalid polynomial')
    def clean(p):
        while len(p) > 1 and not p[-1]:
            p.pop()
        if len(p) > 5 or max(map(abs, p)) > 10000:
            raise ValueError('polynomial exceeds bounds')
        return p
    def visit(n, depth=0):
        if depth > 10:
            raise ValueError('polynomial too deep')
        if isinstance(n, ast.Constant) and type(n.value) is int and abs(n.value) <= 100:
            return [n.value]
        if isinstance(n, ast.Name) and n.id == 'x':
            return [0, 1]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return [-v for v in visit(n.operand, depth+1)]
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = visit(n.left, depth+1), visit(n.right, depth+1)
            if isinstance(n.op, ast.Mult):
                out = [0] * (len(a)+len(b)-1)
                for i, v in enumerate(a):
                    for j, w in enumerate(b):
                        out[i+j] += v*w
            else:
                out = [0] * max(len(a), len(b))
                for i, v in enumerate(a): out[i] += v
                for i, v in enumerate(b): out[i] += v if isinstance(n.op, ast.Add) else -v
            return clean(out)
        raise ValueError('unsupported polynomial')
    return visit(ast.parse(text, mode='eval').body)


def run_program(source, xs, k):
    """Interpret a small Python subset. No exec, imports or external access."""
    if not isinstance(source, str) or len(source) > 3000:
        raise ValueError('invalid program')
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('expected one function')
    fn = tree.body[0]
    if (fn.name != 'solve' or [a.arg for a in fn.args.args] != ['xs', 'k'] or
        fn.decorator_list or fn.args.defaults or fn.args.kw_defaults or fn.args.vararg or
        fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs or fn.returns or
        any(a.annotation for a in fn.args.args)):
        raise ValueError('expected solve(xs, k)')
    env = {'xs': list(xs), 'k': int(k)}
    budget = [5000]
    def tick():
        budget[0] -= 1
        if budget[0] < 0: raise ValueError('program exceeded step budget')
    def bounded(v):
        if type(v) in (int, bool) and abs(v) <= 10**9: return v
        if isinstance(v, (list, range)) and len(v) <= 100: return v
        raise ValueError('value exceeds bounds')
    def expr(n):
        tick()
        if isinstance(n, ast.Constant) and type(n.value) in (int, bool): return bounded(n.value)
        if isinstance(n, ast.Name) and n.id in env: return env[n.id]
        if isinstance(n, ast.List): return bounded([expr(x) for x in n.elts])
        if isinstance(n, ast.Subscript):
            value = expr(n.value)
            if isinstance(n.slice, ast.Slice):
                sl = n.slice
                return bounded(value[slice(*(expr(x) if x else None for x in (sl.lower, sl.upper, sl.step)))])
            return bounded(value[expr(n.slice)])
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.Not)):
            v = expr(n.operand); return bounded(-v if isinstance(n.op, ast.USub) else not v)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
            a, b = expr(n.left), expr(n.right)
            if isinstance(n.op, ast.Add): v = a+b
            elif isinstance(n.op, ast.Sub): v = a-b
            elif isinstance(n.op, ast.Mult):
                if type(a) not in (int, bool) or type(b) not in (int, bool): raise ValueError('integer multiply only')
                v = a*b
            elif isinstance(n.op, ast.FloorDiv): v = a//b
            else: v = a%b
            return bounded(v)
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a, b = expr(n.left), expr(n.comparators[0]); op = n.ops[0]
            if isinstance(op, ast.Eq): return a == b
            if isinstance(op, ast.NotEq): return a != b
            if isinstance(op, ast.Lt): return a < b
            if isinstance(op, ast.LtE): return a <= b
            if isinstance(op, ast.Gt): return a > b
            if isinstance(op, ast.GtE): return a >= b
            if isinstance(op, ast.In): return a in b
            if isinstance(op, ast.NotIn): return a not in b
        if isinstance(n, ast.Call) and not n.keywords:
            args = [expr(a) for a in n.args]
            funcs = {'len': len, 'range': range, 'sum': sum, 'min': min,
                     'max': max, 'abs': abs, 'sorted': sorted}
            if isinstance(n.func, ast.Name) and n.func.id in funcs:
                if n.func.id == 'range' and len(args) not in (1, 2, 3): raise ValueError('range arguments')
                return bounded(funcs[n.func.id](*args))
            if (isinstance(n.func, ast.Attribute) and n.func.attr == 'append' and
                isinstance(n.func.value, ast.Name) and n.func.value.id in env and len(args) == 1):
                target = env[n.func.value.id]
                if type(target) is not list or len(target) >= 100: raise ValueError('invalid append')
                target.append(args[0]); return 0
        raise ValueError('unsupported expression')
    def assign(target, value):
        if isinstance(target, ast.Name) and not target.id.startswith('_'):
            env[target.id] = bounded(value); return
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            v = env[target.value.id]
            if type(v) is not list: raise ValueError('assignment target')
            v[expr(target.slice)] = bounded(value); return
        raise ValueError('unsupported assignment')
    def block(stmts):
        for s in stmts:
            tick()
            if isinstance(s, ast.Return): return True, expr(s.value) if s.value else 0
            if isinstance(s, ast.Assign) and len(s.targets) == 1: assign(s.targets[0], expr(s.value))
            elif isinstance(s, ast.Expr): expr(s.value)
            elif isinstance(s, ast.If):
                done, value = block(s.body if expr(s.test) else s.orelse)
                if done: return True, value
            elif isinstance(s, ast.For) and not s.orelse:
                items = expr(s.iter)
                if not isinstance(items, (list, range)): raise ValueError('invalid loop')
                for item in list(items):
                    assign(s.target, item)
                    done, value = block(s.body)
                    if done: return True, value
            elif not isinstance(s, ast.Assign): raise ValueError('unsupported statement')
        return False, 0
    done, value = block(fn.body)
    if not done: raise ValueError('missing return')
    return value


def code_reference(kind, xs, k):
    if kind == 'reverse': return xs[::-1]
    if kind == 'differences': return [b-a for a, b in zip(xs, xs[1:])]
    if kind == 'prefix': return list(itertools.accumulate(xs))
    if kind == 'rotate':
        if not xs: return []
        k %= len(xs); return xs[k:] + xs[:k]
    if kind == 'unique': return sorted(set(xs))
    if kind == 'count': return sum(x == k for x in xs)
    if kind == 'max_slice': return max([0] + [sum(xs[i:j]) for i in range(len(xs)) for j in range(i+1, len(xs)+1)])
    if kind == 'pairs': return sum(xs[i]+xs[j] == k for i in range(len(xs)) for j in range(i+1, len(xs)))
    raise ValueError('unknown coding exercise')


CODE_KINDS = ('prefix', 'rotate', 'unique', 'count', 'reverse', 'differences', 'max_slice', 'pairs')
TRAIN_CODE_KINDS = CODE_KINDS[:4]
CODE_DESCRIPTIONS = {
    'prefix': 'return the list of running sums',
    'rotate': 'rotate the list left by k positions (modulo length)',
    'unique': 'return the sorted distinct elements',
    'count': 'count elements equal to k',
    'reverse': 'return the reversed list',
    'differences': 'return successive differences xs[i+1]-xs[i]',
    'max_slice': 'return the maximum contiguous slice sum, allowing the empty slice',
    'pairs': 'count index pairs i<j whose elements sum to k',
}


def seed_program(kind, variant):
    """Reference programs for development kinds only."""
    head = ('def solve(xs, k):\n    ys = []\n    for x in xs:\n'
            '        ys.append(x + %d)\n' % variant)
    bodies = {
        'prefix': '    out = []\n    total = 0\n    for x in ys:\n        total = total + x\n        out.append(total)\n    return out\n',
        'rotate': '    if len(ys) == 0:\n        return []\n    n = k % len(ys)\n    return ys[n:] + ys[:n]\n',
        'unique': '    out = []\n    for x in ys:\n        if x not in out:\n            out.append(x)\n    return sorted(out)\n',
        'count': '    total = 0\n    for x in ys:\n        if x == k:\n            total = total + 1\n    return total\n',
    }
    return head + bodies[kind]


def code_cases(kind, variant=0, seed=711):
    rng = random.Random(seed)
    return [(xs, k, code_reference(kind, [v+variant for v in xs], k)) for xs, k in
            [([], 0), ([1], 1), ([2, -1, 2], 2)] +
            [([rng.randint(-8, 8) for _ in range(rng.randint(0, 8))], rng.randint(0, 6))
             for _ in range(12)]]


def extension_task(raw):
    family = raw.get('family')
    if family == 'counting':
        rows, cols, blocked = raw.get('rows'), raw.get('cols'), raw.get('blocked')
        if (type(rows) is not int or type(cols) is not int or not 2 <= rows <= 8 or
            not 2 <= cols <= 8 or not isinstance(blocked, list) or len(blocked) > 20 or
            not all(isinstance(p, list) and len(p) == 2 and all(type(v) is int for v in p)
                    and 0 <= p[0] < rows and 0 <= p[1] < cols for p in blocked)):
            raise ValueError('invalid grid counting task')
        cells = sorted(set(map(tuple, blocked)))
        if (0, 0) in cells or (rows-1, cols-1) in cells: raise ValueError('blocked endpoint')
        ways = [[0]*cols for _ in range(rows)]; ways[0][0] = 1
        for i in range(rows):
            for j in range(cols):
                if (i,j) in cells: ways[i][j] = 0
                elif i or j: ways[i][j] = (ways[i-1][j] if i else 0) + (ways[i][j-1] if j else 0)
        task = {'family': family, 'rows': rows, 'cols': cols, 'blocked': list(map(list, cells))}
        reference = {'answer': ways[-1][-1]}
    elif family == 'modular':
        a, b, m = (raw.get(k) for k in ('base', 'exponent', 'modulus'))
        if not all(type(v) is int for v in (a,b,m)) or not (0 <= a <= 100 and 0 <= b <= 100 and 2 <= m <= 100):
            raise ValueError('invalid modular task')
        task = {'family': family, 'base': a, 'exponent': b, 'modulus': m}
        reference = {'answer': pow(a, b, m)}
    elif family == 'system':
        a, b, c, d, e, f = (raw.get(k) for k in 'abcdef')
        if not all(type(v) is int and abs(v) <= 100 for v in (a,b,c,d,e,f)):
            raise ValueError('invalid system')
        det = a*e-b*d
        if not det or (c*e-b*f) % det or (a*f-c*d) % det:
            raise ValueError('require unique integer solution')
        task = dict(zip('abcdef', (a,b,c,d,e,f)), family=family)
        reference = {'solution': [(c*e-b*f)//det, (a*f-c*d)//det]}
    elif family == 'identity':
        left, right = raw.get('left'), raw.get('right')
        a, b = polynomial(left), polynomial(right)
        if a != b or left == right: raise ValueError('identity must be true and nontrivial')
        task = {'family': family, 'left': left, 'right': right}
        reference = {'coefficients': a}
    elif family == 'quadratic':
        a, b, c = (raw.get(x) for x in ('a', 'b', 'c'))
        if not all(type(v) is int and abs(v) <= 100 for v in (a,b,c)) or not a:
            raise ValueError('invalid quadratic')
        roots = [x for x in range(-30, 31) if a*x*x+b*x+c == 0]
        if len(roots) != 2: raise ValueError('require two distinct bounded integer roots')
        task = {'family': family, 'a': a, 'b': b, 'c': c}; reference = {'roots': roots}
    elif family == 'code':
        kind = raw.get('kind')
        variant = raw.get('variant', 0)
        if kind not in CODE_KINDS or type(variant) is not int or not 0 <= variant <= 3:
            raise ValueError('unknown coding exercise')
        # Each kind defines a general function, with hidden test inputs.
        task = {'family': family, 'kind': kind, 'variant': variant}; reference = None
    else:
        raise ValueError('unknown extension family')
    key = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
    return task, reference, key


def extension_valid(task, reference, answer, test_seed=711):
    try:
        if not isinstance(answer, dict): return False
        if task['family'] == 'quadratic':
            roots = answer.get('roots')
            return (isinstance(roots, list) and all(type(x) is int for x in roots) and
                    sorted(roots) == reference['roots'])
        if task['family'] in ('counting', 'modular'):
            return type(answer.get('answer')) is int and answer['answer'] == reference['answer']
        if task['family'] == 'system':
            sol = answer.get('solution')
            return (isinstance(sol, list) and len(sol) == 2 and all(type(v) is int for v in sol)
                    and sol == reference['solution'])
        if task['family'] == 'identity':
            steps = answer.get('steps')
            return (isinstance(steps, list) and 2 <= len(steps) <= 8 and
                    steps[0] == task['left'] and steps[-1] == task['right'] and
                    all(polynomial(s) == reference['coefficients'] for s in steps))
        if task['family'] == 'code':
            # The restricted interpreter runs in a separate process with a
            # wall timeout. Source is parsed as data and never executed by Python.
            payload = json.dumps({'task': task, 'answer': answer, 'seed': test_seed})
            result = subprocess.run([sys.executable, '-I', os.path.abspath(__file__), '--verify'],
                                    input=payload, text=True, capture_output=True, timeout=5)
            return result.returncode == 0 and result.stdout.strip() == 'true'
    except (ValueError, SyntaxError, TypeError, IndexError, KeyError, ZeroDivisionError,
            OverflowError, RecursionError, MemoryError, subprocess.SubprocessError, OSError):
        return False
    return False


def extra_suite(seed, per_family, level, excluded=(), code_kinds=TRAIN_CODE_KINDS):
    rng, seen, out = random.Random(seed), set(excluded), []
    for family in ('identity', 'quadratic', 'system', 'code'):
        added = 0
        for _ in range(20000):
            if added == per_family: break
            if family == 'identity':
                a, b = rng.randint(1, 12), rng.randint(1, 12)
                left = '(x+%d)*(x+%d)' % (a, b)
                right = 'x*x+%d*x+%d' % (a+b, a*b)
                raw = {'family': family, 'left': left, 'right': right}
            elif family == 'system':
                a, b, d, e = (rng.randint(-12, 12) for _ in range(4))
                x, y = rng.randint(-5, 5), rng.randint(-5, 5)
                raw = dict(zip('abcdef', (a,b,a*x+b*y,d,e,d*x+e*y)), family=family)
            elif family == 'quadratic':
                a, b = rng.sample(range(-min(12, 3+level), min(12, 3+level)+1), 2)
                raw = {'family': family, 'a': 1, 'b': -(a+b), 'c': a*b}
            else:
                raw = {'family': family, 'kind': rng.choice(code_kinds),
                       'variant': rng.randrange(4)}
            try: item = extension_task(raw)
            except (ValueError, SyntaxError, TypeError): continue
            if item[2] not in seen:
                seen.add(item[2]); out.append(item); added += 1
        else:
            raise ValueError('not enough distinct %s tasks' % family)
    return out


def confidence_interval(values, seed=0, samples=2000):
    """Percentile bootstrap over independent run level measurements."""
    import statistics
    if not values: return {'n': 0, 'mean': None, 'low': None, 'high': None}
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(samples))
    return {'n': len(values), 'mean': statistics.mean(values),
            'low': means[int(.025*(samples-1))], 'high': means[int(.975*(samples-1))],
            'note': 'run-level bootstrap; few runs give unreliable intervals'}


def paired_trial_interval(differences, seed=0, samples=2000):
    """Bootstrap paired trial and task axes without treating pairs as independent."""
    if not differences or not differences[0]:
        return {'mean': None, 'low': None, 'high': None, 'trials': 0, 'tasks': 0}
    n, m = len(differences), len(differences[0])
    if any(len(row) != m for row in differences):
        raise ValueError('paired trials must share the same evaluation tasks')
    mean = sum(map(sum, differences)) / (n*m)
    if n < 2 or m < 2:
        return {'mean': mean, 'low': None, 'high': None, 'trials': n, 'tasks': m}
    rng, draws = random.Random(seed), []
    for _ in range(samples):
        rows = [rng.randrange(n) for _ in range(n)]
        cols = [rng.randrange(m) for _ in range(m)]
        draws.append(sum(differences[i][j] for i in rows for j in cols) / (n*m))
    draws.sort()
    return {'mean': mean, 'low': draws[int(.025*(samples-1))],
            'high': draws[int(.975*(samples-1))], 'trials': n, 'tasks': m,
            'note': 'Exploratory bootstrap over paired trials and shared tasks.'}


def difficulty(task):
    """Bounded structural difficulty estimate, independent of model ratings."""
    family = task['family']
    if family == 'math':
        return min(6, 1 + sum(isinstance(n, ast.BinOp) for n in
                              ast.walk(ast.parse(task['expression'], mode='eval'))))
    if family == 'logic': return min(6, len(task['names']))
    if family == 'algorithm': return min(6, task['n'] - 2)
    if family == 'identity': return min(6, len(polynomial(task['left'])) + 1)
    if family == 'quadratic': return 4
    if family == 'system': return 5
    if family == 'algebra': return 2
    if family == 'code': return min(6, 2 + CODE_KINDS.index(task['kind']) // 2)
    return 1


def out_of_distribution_suite(seed, count):
    """Evaluation only task types excluded from all training and selection."""
    rng, tasks, seen = random.Random(seed), [], set()
    for family in ('counting', 'modular'):
        while sum(t[0]['family'] == family for t in tasks) < count:
            if family == 'counting':
                rows, cols = rng.randint(3, 8), rng.randint(3, 8)
                cells = [(i,j) for i in range(rows) for j in range(cols)
                         if (i,j) not in ((0,0), (rows-1,cols-1))]
                raw = {'family': family, 'rows': rows, 'cols': cols,
                       'blocked': [list(p) for p in rng.sample(cells, rng.randint(0, min(8,len(cells))))]}
            else:
                raw = {'family': family, 'base': rng.randint(2,100),
                       'exponent': rng.randint(2,100), 'modulus': rng.randint(2,100)}
            item = extension_task(raw)
            if item[2] not in seen: seen.add(item[2]); tasks.append(item)
    return tasks


if __name__ == '__main__' and sys.argv[1:] == ['--verify']:
    try:
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
            resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
        except (ImportError, AttributeError, OSError, ValueError):
            pass  # The parent still enforces a wall timeout.
        payload = json.loads(sys.stdin.read(12000))
        task, answer = payload['task'], payload['answer']
        valid = task['family'] == 'code' and all(
            run_program(answer.get('code'), xs, k) == expected
            for xs, k, expected in code_cases(task['kind'], task['variant'], payload['seed']))
        print('true' if valid else 'false')
    except Exception:
        print('false')
