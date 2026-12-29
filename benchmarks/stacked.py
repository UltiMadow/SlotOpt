"""Compare shared BSGS, shifted tiles and side-by-side Q/K/V packing."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.bert import load_fixture
from benchmarks.run import measure
from slotopt.schedule import Case, compile_case
from slotopt.stacked import compile_stacked


WORKLOADS = {
    "n32-b32": (32, 32, 8, 4, (4, 8)),
    "n64-b16": (64, 16, 13, 8, (8, 13)),
    "bert": (128, 8, 22, 8, (11, 16)),
    "n256-b4": (256, 4, 26, 13, (16, 26)),
}
SEED = 733
REPEATS = 15


@dataclass(frozen=True)
class Stacked(Case):
    """Separate identity even when b matches the unreplicated baseline."""

    def __post_init__(self):
        super().__post_init__()
        if self.r != 1 or self.fixed or not self.share:
            raise ValueError("stacked plans require a regular input and shared rotations")


def plans(name):
    _, _, baseline, shifted, widths = WORKLOADS[name]
    return (Case(1, baseline), Case(4, shifted, fixed=True, gather_width=2, shifted=True),
            *(Stacked(1, width) for width in widths))


def compile_plan(w, layout, case):
    if isinstance(case, Stacked):
        return compile_stacked(w, layout, case.b)
    return compile_case(w, layout, case)


def run(name, dest, model):
    if any(os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1")
    if name is None:
        for key in WORKLOADS:
            print(key, flush=True)
            subprocess.run([sys.executable, "-u", "-m", "benchmarks.stacked", "--worker", key,
                            "--output", str(dest), "--model", str(model)], check=True)
        return
    n, batch, *_ = WORKLOADS[name]
    measure(dest / (name + ".csv"), plans(name), n=n, batch=batch, seed=SEED,
            depth=2, repeats=REPEATS, compiler=compile_plan, hoist_only=True,
            fixture=load_fixture(model) if name == "bert" else None,
            case_fields=lambda p: {"stacked": int(isinstance(p, Stacked))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/stacked"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--worker", choices=WORKLOADS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run(args.worker, args.output, args.model)
