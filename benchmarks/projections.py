"""Change only the number of independent outputs for two four-tile schedules."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmarks.run import measure
from benchmarks.stacked import Stacked, compile_plan
from slotopt.compiler import Layout
from slotopt.routing import verify_routes, weight_labels
from slotopt.schedule import Case


N, BATCH, SLOTS = 128, 8, 4096
REPEATS = 15
TRIALS = [(941, m) for m in (1, 2, 3, 4)] + [(947, m) for m in (4, 3, 2, 1)]
CASES = (Case(4, 8, fixed=True, gather_width=2, shifted=True), Stacked(1, 11), Stacked(1, 16))


def source(seed, m):
    return dict(distribution="uniform [-1, 1]", seed=seed, matrices=4, prefix=m,
                input="one fixed feature array drawn after four matrices")


def fixture(seed, m):
    if (seed, m) not in TRIALS:
        raise ValueError("unknown projection study")
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, (4, N, N))
    return w[:m], rng.uniform(-1, 1, (N, BATCH)), source(seed, m)


def design(*, verify):
    """Rebuild the graphs before timing, or use analytic counts in the offline audit."""
    studies = []
    boundary = Layout(N, BATCH, SLOTS)
    for seed, m in TRIALS:
        plans = []
        if verify:
            w, _, _ = fixture(seed, m)
        for p in CASES:
            stacked = isinstance(p, Stacked)
            if verify:
                internal = Layout(N, BATCH, SLOTS, p.r)
                tagged = compile_plan(weight_labels(N, m), internal, p)
                actual = compile_plan(w, internal, p)
                check = verify_routes(tagged, boundary, concrete=actual, weights=w)
                coverage = asdict(check)
                del actual, tagged
            else:
                products = N if stacked else m*N//4
                coverage = dict(slots=SLOTS, projections=m, terms=m*N*SLOTS,
                                weight_entries=products*SLOTS, substitutions_checked=True)
            plans.append(dict(stacked=stacked, **asdict(p), **coverage))
        studies.append(dict(source=source(seed, m), plans=plans))
    return dict(n=N, batch=BATCH, slots=SLOTS, repeats=REPEATS, studies=studies)


def run(dest, worker=None):
    if worker is None:
        dest.mkdir(parents=True)
        checked = design(verify=True)
        if checked != design(verify=False):
            raise ValueError("preflight coverage mismatch")
        (dest / "design.json").write_text(json.dumps(checked, indent=2) + "\n")
        for i, (seed, m) in enumerate(TRIALS):
            print(f"Fixture {seed}, {m} projections", flush=True)
            subprocess.run([sys.executable, "-u", "-m", "benchmarks.projections",
                            "--worker", str(i), "--output", str(dest)], check=True,
                           env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
        return

    if json.loads((dest / "design.json").read_text()) != design(verify=False):
        raise ValueError("projection study design mismatch")
    seed, m = TRIALS[worker]
    path = dest / f"seed{seed}-m{m}.csv"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    measure(path, CASES, n=N, batch=BATCH, slots=SLOTS, depth=2, repeats=REPEATS,
            seed=seed, projections=m, fixture=fixture(seed, m), hoist_only=True,
            compiler=compile_plan, case_fields=lambda p: dict(
                projections=m, stacked=int(isinstance(p, Stacked))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/projections"))
    parser.add_argument("--worker", type=int, choices=range(len(TRIALS)), help=argparse.SUPPRESS)
    args = parser.parse_args()
    run(args.output, args.worker)
