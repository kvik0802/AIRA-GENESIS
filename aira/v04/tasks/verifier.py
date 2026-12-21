"""Verification engine: check final answers independently.

The evaluator never rewards a convincing explanation - it extracts the final
answer and checks it against the known answer, or executes generated code
against its tests.
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .generators import Task

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
FINAL_ANSWER_RE = re.compile(r"final answer\s*[:=]\s*(.+)", re.I)


def extract_final_answer(text: str) -> str:
    """Prefer an explicit 'Final answer: X'; otherwise the last number / line."""
    m = FINAL_ANSWER_RE.search(text)
    if m:
        text = m.group(1)
    numbers = NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _to_number(value: str) -> float | None:
    try:
        return float(value.strip())
    except (ValueError, AttributeError):
        return None


def verify_numeric(predicted: str, expected: str) -> bool:
    p, e = _to_number(extract_final_answer(predicted)), _to_number(expected)
    if p is None or e is None:
        return False
    return math.isclose(p, e, rel_tol=1e-6, abs_tol=1e-6)


def verify_text(predicted: str, expected: str) -> bool:
    norm = lambda s: " ".join(s.lower().split())
    return norm(extract_final_answer(predicted)) == norm(expected) or norm(expected) in norm(predicted)


def verify_code(code: str, tests: list[str], timeout: float = 10.0) -> tuple[bool, str]:
    """Run generated code plus its tests in a subprocess with a timeout."""
    program = code + "\n\n" + "\n".join(tests) + "\nprint('ALL TESTS PASSED')\n"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        ok = result.returncode == 0 and "ALL TESTS PASSED" in result.stdout
        return ok, (result.stdout + result.stderr).strip()[-2000:]


def verify_task(task: Task, model_output: str) -> dict:
    """Independent check of a model output against a task's known answer."""
    if task.verifier == "code":
        ok, detail = verify_code(model_output, task.tests)
    elif task.verifier == "text":
        ok, detail = verify_text(model_output, task.answer), ""
    else:
        ok, detail = verify_numeric(model_output, task.answer), ""
    return {"task_id": task.id, "template": task.template, "passed": bool(ok), "detail": detail}
