"""Replay an independently supplied source, flat target and block witness."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .validation import DEFAULT_BUDGET, Verdict, validate


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def replay(source, program, witness, *, budget=DEFAULT_BUDGET, strategy="paths", stats=None):
    try:
        return validate(load(source), load(program), load(witness), budget=budget,
                        strategy=strategy, stats=stats)
    except (OSError, ValueError) as error:
        return Verdict("REJECT", f"invalid input: {error}")
    except (RecursionError, MemoryError):
        return Verdict("UNKNOWN", "resource limit during replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "program", "witness"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--strategy", choices=("paths", "memo"), default="paths")
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()
    args.stats = {} if args.stats else None
    result = replay(**vars(args))
    data = asdict(result)
    if args.stats is not None:
        data["stats"] = args.stats
    print(json.dumps(data))
    return {"ACCEPT": 0, "REJECT": 1, "UNKNOWN": 2}[result.status]


if __name__ == "__main__":
    raise SystemExit(main())
