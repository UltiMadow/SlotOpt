"""Paired tests with or without OpenFHE rotation precomputation."""

import argparse
from pathlib import Path

from benchmarks.bert import load_fixture
from benchmarks.gather import plans
from benchmarks.run import measure

CASES = tuple(plans("bert")[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--output", default="artifacts/hoist/bert.csv")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    measure(args.output, CASES, n=128, batch=8, depth=2, seed=307, repeats=args.repeats,
            fixture=load_fixture(args.model), compare_hoisting=True)
