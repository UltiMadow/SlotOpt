"""Compare two server-side conversions and unreplicated QKV on identical inputs."""

import argparse
import math
from pathlib import Path

from benchmarks.bert import load_fixture
from benchmarks.run import measure
from slotopt.schedule import Case


# Shape, unreplicated baby widths, replication and replicated baby width.
WORKLOADS = {
    "n64-b1": (64, 1, (13,), 32, 2),
    "n64-b16": (64, 16, (13,), 4, 8),
    "bert": (128, 8, (11, 22), 4, 8),
}


def plans(workload):
    n, _, widths, r, b = WORKLOADS[workload]
    return [Case(1, k) for k in widths] + [Case(r, b, fixed=True, gather_width=g)
                                           for g in (0, math.isqrt(n))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/gather"))
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    n, batch, *_ = WORKLOADS[args.workload]
    measure(args.output / (args.workload + ".csv"), plans(args.workload),
            n=n, batch=batch, depth=2, seed=211, repeats=args.repeats,
            fixture=load_fixture(args.model) if args.workload == "bert" else None)
