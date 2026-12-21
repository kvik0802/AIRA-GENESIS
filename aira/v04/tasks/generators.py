"""Procedural reasoning task generators (curriculum stages R1-R8).

Every generated task has a known answer and a deterministic verifier - the
evaluator checks the final answer, never the plausibility of the explanation.

Each task records its `template` (problem family); dataset splitting is done by
template, never by individual example, so near-identical problems cannot appear
in both training and testing.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field


@dataclass
class Task:
    id: str
    stage: str        # R1..R8
    family: str
    template: str     # split key - all examples of one template stay together
    seed: int
    prompt: str
    answer: str       # canonical final answer (what the verifier checks)
    solution: str     # worked solution (training target)
    verifier: str = "numeric"  # numeric | text | code
    tests: list[str] = field(default_factory=list)  # code tasks: assert statements

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- R1
def gen_arithmetic(rng: random.Random, seed: int) -> Task:
    op = rng.choice(["+", "-", "*"])
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    if op == "-":
        a, b = max(a, b), min(a, b)
    result = {"+": a + b, "-": a - b, "*": a * b}[op]
    template = {"+": "arithmetic_add", "-": "arithmetic_sub", "*": "arithmetic_mul"}[op]
    return Task(
        id=f"R1-{template}-{seed}", stage="R1", family="arithmetic", template=template,
        seed=seed, prompt=f"Compute: {a} {op} {b}",
        answer=str(result), solution=f"{a} {op} {b} = {result}\nFinal answer: {result}",
    )


def gen_arithmetic_chain(rng: random.Random, seed: int) -> Task:
    a, b, c = rng.randint(2, 20), rng.randint(2, 12), rng.randint(2, 9)
    result = (a + b) * c
    return Task(
        id=f"R1-arithmetic_chain-{seed}", stage="R1", family="arithmetic",
        template="arithmetic_chain", seed=seed,
        prompt=f"Compute: ({a} + {b}) * {c}",
        answer=str(result),
        solution=f"({a} + {b}) = {a + b}\n{a + b} * {c} = {result}\nFinal answer: {result}",
    )


def gen_comparison(rng: random.Random, seed: int) -> Task:
    a, b = rng.randint(1, 500), rng.randint(1, 500)
    op = rng.choice(["<", ">", "=="])
    truth = {"<": a < b, ">": a > b, "==": a == b}[op]
    return Task(
        id=f"R1-comparison-{seed}", stage="R1", family="arithmetic",
        template="comparison", seed=seed,
        prompt=f"Is it true that {a} {op} {b}? Answer yes or no.",
        answer="yes" if truth else "no",
        solution=f"{a} {op} {b} is {'true' if truth else 'false'}.\nFinal answer: {'yes' if truth else 'no'}",
        verifier="text",
    )


# --------------------------------------------------------------------- R2
def gen_pattern(rng: random.Random, seed: int) -> Task:
    if rng.random() < 0.5:
        start, step = rng.randint(1, 20), rng.randint(2, 9)
        seq = [start + step * i for i in range(5)]
        nxt, tmpl, rule = start + step * 5, "pattern_arithmetic", f"add {step} each time"
    else:
        start, ratio = rng.randint(1, 3), rng.randint(2, 3)
        seq = [start * ratio ** i for i in range(5)]
        nxt, tmpl, rule = start * ratio ** 5, "pattern_geometric", f"multiply by {ratio} each time"
    return Task(
        id=f"R2-{tmpl}-{seed}", stage="R2", family="patterns", template=tmpl, seed=seed,
        prompt=f"What is the next number? {', '.join(map(str, seq))}",
        answer=str(nxt),
        solution=f"Sequence: {', '.join(map(str, seq))}\nRule: {rule}\nFinal answer: {nxt}",
    )


def gen_pattern_alt(rng: random.Random, seed: int) -> Task:
    a, b = rng.randint(1, 9), rng.randint(10, 30)
    seq = [a if i % 2 == 0 else b for i in range(6)]
    nxt = a
    return Task(
        id=f"R2-pattern_alternating-{seed}", stage="R2", family="patterns",
        template="pattern_alternating", seed=seed,
        prompt=f"What is the next number? {', '.join(map(str, seq))}",
        answer=str(nxt),
        solution=(f"Sequence: {', '.join(map(str, seq))}\n"
                  f"Rule: alternate {a}, {b}\nFinal answer: {nxt}"),
    )


def gen_pattern_squares(rng: random.Random, seed: int) -> Task:
    offset = rng.randint(0, 2)
    seq = [(i + 1 + offset) ** 2 for i in range(5)]
    nxt = (6 + offset) ** 2
    return Task(
        id=f"R2-pattern_squares-{seed}", stage="R2", family="patterns",
        template="pattern_squares", seed=seed,
        prompt=f"What is the next number? {', '.join(map(str, seq))}",
        answer=str(nxt),
        solution=(f"Sequence: {', '.join(map(str, seq))}\n"
                  f"Rule: perfect squares\nFinal answer: {nxt}"),
    )


# --------------------------------------------------------------------- R3
def gen_symbolic(rng: random.Random, seed: int) -> Task:
    x = rng.randint(-9, 9)
    a = rng.randint(2, 9)
    b = rng.randint(-20, 20)
    c = a * x + b
    sign = "+" if b >= 0 else "-"
    return Task(
        id=f"R3-symbolic-{seed}", stage="R3", family="symbolic", template="linear_equation",
        seed=seed, prompt=f"Solve for x: {a}x {sign} {abs(b)} = {c}",
        answer=str(x),
        solution=(f"{a}x {sign} {abs(b)} = {c}\n"
                  f"{a}x = {c - b}\n"
                  f"x = {c - b} / {a} = {x}\nFinal answer: {x}"),
    )


def gen_two_sided_equation(rng: random.Random, seed: int) -> Task:
    x = rng.randint(-5, 5)
    a = rng.randint(3, 9)
    c = rng.randint(1, a - 1)
    b = rng.randint(-9, 9)
    d = (a - c) * x + b
    sign_b = "+" if b >= 0 else "-"
    return Task(
        id=f"R3-two_sided-{seed}", stage="R3", family="symbolic",
        template="two_sided_equation", seed=seed,
        prompt=f"Solve for x: {a}x {sign_b} {abs(b)} = {c}x + {d}",
        answer=str(x),
        solution=(f"{a}x {sign_b} {abs(b)} = {c}x + {d}\n"
                  f"{a - c}x = {d - b}\n"
                  f"x = {d - b} / {a - c} = {x}\nFinal answer: {x}"),
    )


# --------------------------------------------------------------------- R4
def gen_logic(rng: random.Random, seed: int) -> Task:
    if rng.random() < 0.5:
        names = rng.sample(["Ada", "Ben", "Cleo", "Dmitri", "Elena"], 3)  # names[0] tallest
        q = rng.choice(["tallest", "shortest"])
        answer = names[0] if q == "tallest" else names[2]
        return Task(
            id=f"R4-logic-order-{seed}", stage="R4", family="logic", template="ordering",
            seed=seed,
            prompt=(f"{names[0]} is taller than {names[1]}. {names[1]} is taller than {names[2]}.\n"
                    f"Who is the {q}?"),
            answer=answer,
            solution=f"Order: {names[0]} > {names[1]} > {names[2]}\nFinal answer: {answer}",
            verifier="text",
        )
    a, b, c = rng.sample(["birds", "mammals", "animals", "movers", "living things"], 3)
    if rng.random() < 0.5:  # valid syllogism
        prompt = f"All {a} are {b}. All {b} are {c}. Are all {a} {c}? Answer yes or no."
        answer, why = "yes", f"every {a} is a {b}, and every {b} is a {c}"
        tmpl = "syllogism_valid"
    else:  # invalid inference
        prompt = f"All {a} are {b}. Some {b} are {c}. Are all {a} {c}? Answer yes or no."
        answer, why = "no", f"some {b} being {c} says nothing about all {a}"
        tmpl = "syllogism_invalid"
    return Task(
        id=f"R4-{tmpl}-{seed}", stage="R4", family="logic", template=tmpl, seed=seed,
        prompt=prompt, answer=answer,
        solution=f"Reasoning: {why}.\nFinal answer: {answer}",
        verifier="text",
    )


def gen_logic_membership(rng: random.Random, seed: int) -> Task:
    a, b = rng.sample(["sparrows", "birds", "animals", "mammals", "living things"], 2)
    z = rng.choice(["Robin", "Tweety", "Kiwi"])
    premise = f"Every {a[:-1]} is a {b[:-1]}." if a.endswith("s") else f"Every {a} is a {b}."
    prompt = f"{premise} {z} is a {a[:-1]}. Is {z} a {b[:-1]}? Answer yes or no."
    return Task(
        id=f"R4-membership-{seed}", stage="R4", family="logic", template="membership",
        seed=seed, prompt=prompt, answer="yes",
        solution=f"{z} is a {a[:-1]}, and every {a[:-1]} is a {b[:-1]}.\nFinal answer: yes",
        verifier="text",
    )


# --------------------------------------------------------------------- R5
def gen_word_problem(rng: random.Random, seed: int) -> Task:
    kind = rng.choice(["shopping", "distance", "work"])
    if kind == "shopping":
        price, count = rng.randint(2, 15), rng.randint(2, 9)
        discount = rng.randint(1, price * count - 1)
        total = price * count - discount
        prompt = (f"{count} books cost {price} dollars each. A discount of {discount} dollars "
                  f"is applied. What is the total price?")
        solution = (f"Cost before discount: {count} x {price} = {price * count}\n"
                    f"After discount: {price * count} - {discount} = {total}\nFinal answer: {total}")
    elif kind == "distance":
        speed, hours = rng.randint(30, 90), rng.randint(2, 7)
        rest = rng.randint(5, 30)
        total = speed * hours - rest
        prompt = (f"A train travels at {speed} km/h for {hours} hours, but stops for {rest} km worth "
                  f"of detour. How many km does it cover?")
        solution = (f"Distance: {speed} x {hours} = {speed * hours}\n"
                    f"Minus detour: {speed * hours} - {rest} = {total}\nFinal answer: {total}")
    else:
        total = rng.choice([12, 18, 20, 24, 30, 36])  # total worker-days
        workers = rng.choice([w for w in (2, 3, 4, 6) if total % w == 0])
        extra_candidates = [e for e in (1, 2, 3, 4) if total % (workers + e) == 0]
        if not extra_candidates:  # fall back to a combination that always divides
            workers = 2
            extra_candidates = [e for e in (1, 2, 3, 4) if total % (workers + e) == 0]
        extra = rng.choice(extra_candidates)
        days = total // workers
        per = total // (workers + extra)
        prompt = (f"{workers} workers finish a job in {days} days. With {extra} more workers "
                  f"(same rate), how many days does it take?")
        solution = (f"Total work: {workers} x {days} = {total} worker-days\n"
                    f"Workers: {workers + extra}\nDays: {total} / {workers + extra} = {per}\nFinal answer: {per}")
        return Task(id=f"R5-work-{seed}", stage="R5", family="word_problems", template="work_rate",
                    seed=seed, prompt=prompt, answer=str(per), solution=solution)
    tmpl = f"word_{kind}"
    return Task(id=f"R5-{tmpl}-{seed}", stage="R5", family="word_problems", template=tmpl,
                seed=seed, prompt=prompt, answer=str(total), solution=solution)


# --------------------------------------------------------------------- R6
def gen_algorithmic(rng: random.Random, seed: int) -> Task:
    if rng.random() < 0.5:
        n, step, acc = rng.randint(5, 20), rng.randint(2, 4), rng.randint(0, 5)
        result = acc + sum(i * step for i in range(1, n))
        code = (f"total = {acc}\nfor i in range(1, {n}):\n    total = total + i * {step}\nprint(total)")
        solution = (f"i runs from 1 to {n - 1}, adding i * {step} each time.\n"
                    f"Sum: {acc} + {step} * (1 + ... + {n - 1}) = {result}")
        tmpl = "trace_for_loop"
    else:
        n, div = rng.randint(20, 100), rng.randint(2, 4)
        count, x = 0, n
        while x >= div:
            x //= div
            count += 1
        result = count
        code = (f"x = {n}\ncount = 0\nwhile x >= {div}:\n    x = x // {div}\n    count += 1\nprint(count)")
        solution = f"Repeatedly divide {n} by {div}: it fits {count} times before dropping below {div}."
        tmpl = "trace_while_loop"
    return Task(
        id=f"R6-{tmpl}-{seed}", stage="R6", family="algorithmic", template=tmpl, seed=seed,
        prompt=f"What does this program print?\n```python\n{code}\n```",
        answer=str(result), solution=f"{solution}\nFinal answer: {result}",
    )


def gen_nested_loop(rng: random.Random, seed: int) -> Task:
    n = rng.randint(4, 12)
    result = n * (n - 1) // 2
    code = (f"count = 0\nfor i in range({n}):\n    for j in range(i):\n"
            f"        count += 1\nprint(count)")
    return Task(
        id=f"R6-nested_loop-{seed}", stage="R6", family="algorithmic",
        template="trace_nested_loop", seed=seed,
        prompt=f"What does this program print?\n```python\n{code}\n```",
        answer=str(result),
        solution=(f"The inner loop runs i times for i = 0..{n - 1}.\n"
                  f"Sum: 0 + 1 + ... + {n - 1} = {result}\nFinal answer: {result}"),
    )


# --------------------------------------------------------------------- R7
CODE_TEMPLATES = {
    "max_of_list": (
        "Write a Python function `solve(numbers)` that returns the largest number in the list.",
        "def solve(numbers):\n    return max(numbers)",
        ["assert solve([3, 1, 4]) == 4", "assert solve([-5, -2]) == -2", "assert solve([7]) == 7"],
    ),
    "count_vowels": (
        "Write a Python function `solve(text)` that returns the number of vowels (a, e, i, o, u) in the string.",
        "def solve(text):\n    return sum(1 for ch in text.lower() if ch in 'aeiou')",
        ["assert solve('hello') == 2", "assert solve('XYZ') == 0", "assert solve('AEIOU') == 5"],
    ),
    "is_palindrome": (
        "Write a Python function `solve(text)` that returns True if the string is a palindrome, else False.",
        "def solve(text):\n    return text == text[::-1]",
        ["assert solve('racecar') is True", "assert solve('abc') is False", "assert solve('') is True"],
    ),
    "sum_evens": (
        "Write a Python function `solve(numbers)` that returns the sum of the even numbers in the list.",
        "def solve(numbers):\n    return sum(n for n in numbers if n % 2 == 0)",
        ["assert solve([1, 2, 3, 4]) == 6", "assert solve([1, 3]) == 0", "assert solve([]) == 0"],
    ),
    "factorial": (
        "Write a Python function `solve(n)` that returns n factorial (n >= 0).",
        "def solve(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result",
        ["assert solve(0) == 1", "assert solve(5) == 120", "assert solve(7) == 5040"],
    ),
    "reverse_string": (
        "Write a Python function `solve(text)` that returns the string reversed.",
        "def solve(text):\n    return text[::-1]",
        ["assert solve('abc') == 'cba'", "assert solve('') == ''", "assert solve('aba') == 'aba'"],
    ),
    "count_odds": (
        "Write a Python function `solve(numbers)` that returns how many odd numbers are in the list.",
        "def solve(numbers):\n    return sum(1 for n in numbers if n % 2 != 0)",
        ["assert solve([1, 2, 3]) == 2", "assert solve([2, 4]) == 0", "assert solve([]) == 0"],
    ),
}


def gen_code(rng: random.Random, seed: int) -> Task:
    tmpl = rng.choice(sorted(CODE_TEMPLATES))
    instruction, solution, tests = CODE_TEMPLATES[tmpl]
    return Task(
        id=f"R7-{tmpl}-{seed}", stage="R7", family="programming", template=tmpl, seed=seed,
        prompt=instruction, answer="tests pass", solution=solution,
        verifier="code", tests=list(tests),
    )


# --------------------------------------------------------------------- R8
def gen_verification(rng: random.Random, seed: int) -> Task:
    base = gen_arithmetic(rng, seed)
    correct_value = int(base.answer)
    is_correct = rng.random() < 0.5
    claimed = correct_value if is_correct else correct_value + rng.choice([-3, -2, -1, 1, 2, 3])
    return Task(
        id=f"R8-verify-{seed}", stage="R8", family="verification", template="check_answer",
        seed=seed,
        prompt=(f"{base.prompt}\nA student answered: {claimed}\n"
                f"Check it. If it is wrong, give the correct answer."),
        answer=str(correct_value),
        solution=(f"The correct value is {correct_value}; the student's {claimed} is "
                  f"{'correct' if is_correct else 'wrong'}.\nFinal answer: {correct_value}"),
    )


STAGE_GENERATORS = {
    "R1": [gen_arithmetic, gen_arithmetic_chain, gen_comparison],
    "R2": [gen_pattern, gen_pattern_alt, gen_pattern_squares],
    "R3": [gen_symbolic, gen_two_sided_equation],
    "R4": [gen_logic, gen_logic_membership],
    "R5": [gen_word_problem],
    "R6": [gen_algorithmic, gen_nested_loop],
    "R7": [gen_code],
    "R8": [gen_verification],
}

STAGE_NAMES = {
    "R1": "Basic operations",
    "R2": "Pattern reasoning",
    "R3": "Symbolic reasoning",
    "R4": "Logical reasoning",
    "R5": "Multi-step problems",
    "R6": "Algorithmic reasoning",
    "R7": "Programming",
    "R8": "Verification",
}


def generate_task(stage: str, seed: int) -> Task:
    rng = random.Random(seed)
    generator = rng.choice(STAGE_GENERATORS[stage])
    return generator(rng, seed)


def generate_dataset(counts: dict[str, int], seed: int = 0) -> list[Task]:
    """counts: stage -> number of examples (e.g. {"R1": 100, "R7": 25})."""
    stage_offset = {s: sum(ord(ch) for ch in s) % 89 for s in STAGE_GENERATORS}
    tasks = []
    for stage, count in counts.items():
        for i in range(count):
            tasks.append(generate_task(stage, seed=seed * 1_000_003 + i * 97 + stage_offset[stage]))
    return tasks
