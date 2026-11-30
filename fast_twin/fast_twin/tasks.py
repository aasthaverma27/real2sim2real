"""Task specs (YAML): scene, object sampling, layout, instructions, success."""
from __future__ import annotations

import re

from .util import TASK_DIR, load_yaml


def load_task(task) -> dict:
    if isinstance(task, dict):
        return task
    p = TASK_DIR / f"{task}.yaml"
    if not p.exists():
        cands = [q for q in TASK_DIR.glob("*.yaml") if q.stem.startswith(str(task))]
        if len(cands) != 1:
            raise FileNotFoundError(f"task {task!r} not found in {TASK_DIR}")
        p = cands[0]
    t = load_yaml(p)
    t.setdefault("id", p.stem)
    return t


def list_tasks():
    return sorted(p.stem for p in TASK_DIR.glob("*.yaml"))


def substitute(x, var: dict):
    """Replace {name} placeholders in strings / nested lists."""
    if isinstance(x, str):
        return re.sub(r"\{(\w+)\}", lambda m: str(var.get(m.group(1), m.group(0))), x)
    if isinstance(x, (list, tuple)):
        return type(x)(substitute(v, var) for v in x)
    if isinstance(x, dict):
        return {k: substitute(v, var) for k, v in x.items()}
    return x


def sample_vars(task: dict, rng, options: dict) -> dict:
    """Draw the task variables in declaration order; options override."""
    out = {}
    for name, spec in (task.get("variables") or {}).items():
        if name in options:
            out[name] = options[name]
            continue
        pool = [v for v in spec["choice"] if v not in out.values()] \
            if spec.get("distinct", True) else list(spec["choice"])
        out[name] = pool[int(rng.integers(len(pool)))]
    # distractors: k objects from a pool, excluding already chosen variables
    dspec = task.get("distractors")
    if dspec:
        if "distractors" in options:
            out["distractors"] = list(options["distractors"])
        else:
            lo, hi = dspec.get("count", [0, 0])
            k = int(rng.integers(lo, hi + 1))
            pool = [v for v in dspec["from"] if v not in out.values()]
            idx = rng.permutation(len(pool))[:k]
            out["distractors"] = [pool[i] for i in sorted(idx)]
    return out
