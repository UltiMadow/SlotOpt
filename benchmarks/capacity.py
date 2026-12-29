"""Held-out synthetic CKKS shapes with predeclared choices at each slot capacity."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.run import measure
from slotopt.schedule import Case, estimate


SLOTS = 4096
SEED = 523
REPEATS = 10
BATCHES = {32: (4, 32, 64, 128, 256), 128: (4, 16, 32, 64), 256: (4, 8, 16, 32)}


def select(n, batch, r, slots=SLOTS):
    """Return a schedule or a precise explanation for an unsupported shape."""
    if any(type(k) is not int or k <= 0 for k in (n, batch, r, slots)) or r not in (1, 2, 4):
        raise ValueError("expected positive dimensions and a study replication of 1, 2 or 4")
    if n*batch > slots:
        return "input_too_large", None
    if n*batch*r > slots:
        return "too_few_tiles", None
    if n % r or slots % (n*batch*r):
        return "incomplete_period", None
    def cost(case):
        counts = estimate(n, batch, slots, case)
        return counts.rotations, len(counts.offsets), case.b
    choices = (Case(r, b, fixed=r > 1, gather_width=2 if r == 4 else 0, shifted=r > 1)
               for b in range(1, n//r+1))
    return "feasible", min(choices, key=cost)


def manifest():
    cells = []
    for n, batches in BATCHES.items():
        for batch in batches:
            for r in (1, 2, 4):
                status, case = select(n, batch, r)
                cells.append(dict(n=n, batch=batch, r=r, status=status,
                                  plan=asdict(case) if case else None))
    return dict(slots=SLOTS, depth=2, hoist=True, seed=SEED, repeats=REPEATS, cells=cells)


def workloads(design):
    """Group manifest rows by input shape, including shapes with no valid plan."""
    grouped = {}
    for cell in design["cells"]:
        plans = grouped.setdefault((cell["n"], cell["batch"]), [])
        if cell["plan"] is not None:
            plans.append(Case(**cell["plan"]))
    return grouped


def run(dest, worker=None):
    if any(os.environ.get(name) != "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before launching")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "design.json"
    if worker is None:
        design = manifest()
        with path.open("x") as stream:
            json.dump(design, stream, indent=2)
            stream.write("\n")
        for (n, batch), plans in workloads(design).items():
            if plans:
                print(f"n={n}, B={batch}, r={[p.r for p in plans]}", flush=True)
                subprocess.run([sys.executable, "-m", "benchmarks.capacity",
                                "--output", str(dest), "--worker", str(n), str(batch)], check=True)
        return
    design = json.loads(path.read_text())
    if design != manifest():
        raise ValueError("frozen design does not match the predeclared study")
    n, batch = worker
    cases = workloads(design).get((n, batch))
    if not cases:
        raise ValueError("no single-input schedule for this shape")
    measure(dest / f"n{n}-b{batch}.csv", cases, n=n, batch=batch, depth=design["depth"],
            slots=design["slots"], seed=design["seed"], repeats=design["repeats"],
            hoist_only=design["hoist"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/capacity"),
                        help="new study directory, with no existing design.json")
    parser.add_argument("--worker", type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run(args.output, args.worker)
