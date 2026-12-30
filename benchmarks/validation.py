"""Cross-check accepted and mutated v1 programs, then measure isolated JSON replay."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
import tracemalloc

import numpy as np

from benchmarks.polynomials import difference
from examples.validation_cases import bert_case, fixture, single, write_case
from slotopt.replay import load, replay
from slotopt.validation import DEFAULT_BUDGET, validate


def hand():
    path = Path(__file__).resolve().parents[1] / "examples" / "phase18"
    return tuple(load(path / (name + ".json")) for name in ("source", "program", "witness"))


def positives():
    yield "hand", hand()
    for n in (2, 3, 4, 8):
        for batch in (1, 2):
            for b in range(1, n+1):
                suffix = f"n{n}-B{batch}-b{b}"
                yield "single-" + suffix, single(np.arange(n*n).reshape(n, n), batch, b)
                for blocks in (3, 4):
                    yield f"ffn{blocks}-" + suffix, fixture(n, blocks, batch, b, residual=True)
    yield "fork", fixture(residual=True, fork=True)


def mutations():
    """Every mutation is executable. The source stays fixed within each family."""
    for name, base in (("hand", hand()), ("branch", fixture(residual=True, fork=True))):
        src, program, witness = base
        for i, op in enumerate(program["ops"]):
            kind = op[0]
            key = f"{name}-r{i+1}"
            if kind == "mul":
                for s in range(program["width"]):
                    case = deepcopy(base)
                    case[1]["ops"][i][2][s] += 1
                    yield f"{key}-weight{s}", case
            elif kind == "rotate":
                case = deepcopy(base)
                case[1]["ops"][i][2] = op[2] % (program["width"]-1) + 1
                yield key+"-shift", case
            elif kind == "add":
                for j in (1, 2):
                    case = deepcopy(base)
                    case[1]["ops"][i][j] = op[3-j]
                    yield f"{key}-repeat{j}", case
            elif kind == "square":
                case = deepcopy(base)
                case[1]["ops"][i] = ["add", op[1], op[1]]
                yield key+"-twice", case
        for i, block in enumerate(witness["blocks"]):
            case = deepcopy(base)
            case[2]["blocks"][i]["slots"][0] = "any"
            yield f"{name}-node{i+1}-unknown", case
            for j, tags in enumerate(block["tags"]):
                case = deepcopy(base)
                case[2]["blocks"][i]["tags"][j][0] = 2 if tags[0] == 1 else 1
                yield f"{name}-node{i+1}-label{j}", case
        for j in range(len(src["outputs"])):
            case = deepcopy(base)
            case[1]["outputs"][j] = 0
            yield f"{name}-out{j}", case
    case = hand()
    case[1]["ops"][1][2] = [1, 1, 1, 1]
    case[1]["ops"][2][2] = [1, -1, 1, -1]
    yield "unobservable-sign", case
    for blocks in (3, 4):
        yield f"missing-carry-{blocks}", fixture(blocks=blocks, omit_carry=True)


def audit_cases():
    rows = []
    for group, generator in (("original", positives), ("mutation", mutations)):
        for name, case in generator():
            verdict = validate(*case)
            diff = difference(*case[:2])
            semantic = "equal" if diff is None else "different"
            rows.append(dict(group=group, case=name, semantic=semantic, status=verdict.status,
                             work=verdict.work, first_difference=str(diff or ""), detail=verdict.detail))
            if (diff is not None and verdict.status == "ACCEPT") or (
                    group == "original" and (diff is not None or verdict.status != "ACCEPT")):
                raise AssertionError(rows[-1])
    return rows


def measure(name, case, rounds, budget=DEFAULT_BUDGET):
    # Exclude export, compilation, oracle and imports. Include JSON parsing and I/O.
    with tempfile.TemporaryDirectory() as directory:
        paths = write_case(Path(directory) / "case", case)
        sizes = [p.stat().st_size for p in paths]
        verdict = replay(*paths, budget=budget)
        if verdict.status == "REJECT":
            raise AssertionError(verdict)
        times = []
        for _ in range(rounds):
            start = perf_counter()
            result = replay(*paths, budget=budget)
            times.append(1000*(perf_counter()-start))
            if result != verdict:
                raise AssertionError(result)
        tracemalloc.start()
        try:
            if replay(*paths, budget=budget) != verdict:
                raise AssertionError("replay changed during memory measurement")
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return dict(case=name, slots=case[1]["width"], source_bytes=sizes[0], program_bytes=sizes[1],
                witness_bytes=sizes[2], budget=budget, status=verdict.status,
                work=verdict.work, rounds=rounds,
                median_ms=f"{median(times):.3f}", python_peak_bytes=peak)


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", default=5, type=int)
    parser.add_argument("--model", type=Path, help="optional full-size validation without CKKS")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive round count required")
    rows = audit_cases()
    print(Counter((r["group"], r["semantic"], r["status"]) for r in rows), flush=True)
    times = [measure("hand", hand(), args.rounds)]
    for n in (3, 8, 16, 32):
        times.append(measure(f"fork-{n}", fixture(n, 3, 2, min(3, n), residual=True,
                                                  fork=True), args.rounds))
    if args.model:
        case = bert_case(args.model)
        for budget in (DEFAULT_BUDGET, 20_000_000):
            times.append(measure("bert-128", case, args.rounds, budget))
            print(times[-1], flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "cases.csv", rows)
    save(args.output / "replay.csv", times)
    for row in times:
        print(row)


if __name__ == "__main__":
    main()
