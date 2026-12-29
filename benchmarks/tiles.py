"""Hold encrypted input, hoisting and output layout fixed while varying replication."""

import argparse
from dataclasses import replace
from math import isqrt
from pathlib import Path

from benchmarks.bert import load_fixture
from benchmarks.gather import WORKLOADS, plans
from benchmarks.run import measure


def tile_plans(name):
    baseline, direct, grouped = plans(name)[-3:]
    tiles = replace(direct, shifted=True)
    return baseline, grouped, tiles, replace(tiles, gather_width=isqrt(tiles.r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/tiles"))
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    n, batch, *_ = WORKLOADS[args.workload]
    measure(args.output / (args.workload + ".csv"), tile_plans(args.workload),
            n=n, batch=batch, depth=2, seed=419, repeats=args.repeats,
            fixture=load_fixture(args.model) if args.workload == "bert" else None, hoist_only=True)
