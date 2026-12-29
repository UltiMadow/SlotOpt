"""Preselect grouping and conversion policies with a separate OpenFHE calibration."""

import argparse
from dataclasses import asdict, replace
import json
from math import isqrt
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.bert import load_fixture
from benchmarks.run import measure
from benchmarks.search import calibrate
from slotopt.schedule import Case, candidates, choose, estimate


WORKLOADS = {"n8-b4": (8, 4), "n16-b2": (16, 2), "n64-b2": (64, 2),
             "n64-b32": (64, 32), "bert": (128, 8)}
SLOTS, REPEATS, SEED, CAL_SEED = 4096, 10, 617, 619
OPS = ("rot0", "rot1", "rot2", "mul0", "mul1", "add1", "add2",
       "prep0", "prep1", "fast0", "fast1")


def policy_design(n, batch, costs):
    """Freeze all choices from primitive costs, with no access to plan timings."""
    space = list(candidates(n, batch, SLOTS, fixed=True, shifted=True, gather_width=isqrt(n)))
    stats = {p: estimate(n, batch, SLOTS, p) for p in space}

    def pick(group, model="hoisted"):
        return choose(group, stats, costs, model=model)

    def vary_layout(width):
        return pick(p for p in space if p.b == min(width, n//p.r))

    default = Case(1, isqrt(n))
    grouping = pick(p for p in space if p.r == 1)
    layout = vary_layout(default.b)
    selected = {
        "default": default,
        "grouping": grouping,
        "layout": layout,
        "layout_then_grouping": pick(p for p in space if replace(p, b=layout.b) == layout),
        "grouping_then_layout": vary_layout(grouping.b),
        "joint": pick(space),
        "ordinary": pick(space, "full"),
        "rotations": pick(space, "rotations"),
    }
    pool = set(space) if n <= 16 else set(selected.values())
    if n > 16:
        for r in sorted({p.r for p in space}):
            same_r = [p for p in space if p.r == r]
            pool.update((pick(same_r), pick(same_r, "rotations")))
    plans = sorted(pool)
    return dict(n=n, batch=batch, candidates=len(space), exhaustive=len(space) == len(plans),
                measured=[dict(plan=asdict(p), predicted_ms=stats[p].score(costs, "hoisted"))
                          for p in plans],
                selected={k: plans.index(p) for k, p in selected.items()})


def design(costs):
    return dict(model="hoisted", slots=SLOTS, depth=2, seed=SEED, repeats=REPEATS,
                costs=costs, workloads={k: policy_design(n, batch, costs)
                                       for k, (n, batch) in WORKLOADS.items()})


def measured(spec):
    return [Case(**record["plan"]) for record in spec["measured"]]


def run(dest, model, worker=None):
    if any(os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1")
    path = dest / "design.json"
    if worker is None:
        dest.mkdir(parents=True, exist_ok=True)
        if path.exists() or (dest / "calibration.csv").exists():
            raise ValueError("please choose a fresh directory for this study")
        costs = calibrate(dest / "calibration.csv", SLOTS, CAL_SEED, hoisting=True)
        frozen = design(costs)
        with path.open("x") as f:
            json.dump(frozen, f, indent=2)
            f.write("\n")
        for name, spec in frozen["workloads"].items():
            print(f"{name}: {len(spec['measured'])}/{spec['candidates']} plans", flush=True)
            subprocess.run([sys.executable, "-u", "-m", "benchmarks.joint",
                            "--output", str(dest), "--model", str(model), "--worker", name],
                           check=True)
        return
    frozen = json.loads(path.read_text())
    if frozen != design(frozen["costs"]):
        raise ValueError("design cannot be replayed from calibration")
    spec = frozen["workloads"][worker]
    measure(dest / (worker + ".csv"), measured(spec), n=spec["n"], batch=spec["batch"],
            slots=SLOTS, depth=2, seed=SEED, repeats=REPEATS, hoist_only=True,
            fixture=load_fixture(model) if worker == "bert" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/joint"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--worker", choices=WORKLOADS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run(args.output, args.model, args.worker)
