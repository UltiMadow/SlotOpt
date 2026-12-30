"""Replay the Phase 23 development cases. Only accepted triples may bind."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.lowering import write_case
from slotopt.runtime import Plain, Prepared
from slotopt.validation import validate
from .cases import (CONFIG, SUM64, SUM256, binary, block, branch, consecutive,
                    legacy, linear, source, square, trials, upstream)


def first_delta(case):
    delta = difference(*case[:2])
    if delta is None:
        return None
    i, j, key, expected, actual = delta
    return [i, j, list(key), str(expected), str(actual)]


def check(name, case):
    """Evaluate semantics before looking at the evidence."""
    delta = first_delta(case)
    verdict = validate(*case)
    wanted = "ACCEPT" if delta is None else "REJECT"
    if verdict.status != wanted:
        raise AssertionError((name, delta, verdict))
    return dict(name=name, difference=delta, **asdict(verdict))


def basis_replay(case):
    plan = VerifiedPlan.from_case(case)
    run = Prepared(plan.graph, Plain())
    n, b = plan.shape
    for x in np.eye(n*b):
        x = x.reshape(n, b)
        got = run(plan.pack(x))
        for result, expected in zip(got, plan.reference(x), strict=True):
            np.testing.assert_array_equal(result, expected)
    return dict(basis=n*b, ids=plan.ids, counts=asdict(plan.graph.counts()))


def bounded():
    """At width 4 vary both masks, the left rotation and the right predecessor.

    Specification at slot i is a[i]*x[i+1] + b[i]*x[i]. The concrete left
    term may be shifted by 1, 2 or 3, and the right term may read that same
    rotated register. Every graph has four live instructions.
    """
    cfg = CONFIG["small"]
    n = cfg["width"]
    slots = list(range(n))
    proof = dict(version=3, blocks=[block(4, slots)])
    for bits in range(1 << (2*n)):
        a = [(bits >> i) & 1 for i in slots]
        b = [(bits >> (i+n)) & 1 for i in slots]
        rows = [{(i+1) % n} if a[i] else set() for i in slots]
        for i in slots:
            if b[i]:
                rows[i].add(i)
        src = source(slots, n, 1, [linear(0, binary(n, rows))], slots)
        for shift in cfg["shifts"]:
            for other in cfg["other"]:
                ops = [["rotate", 0, shift], ["mask", 1, a],
                       ["mask", other, b], ["add", 2, 3]]
                yield (f"{bits}-{shift}-{other}", (src, dict(version=1, width=n, ops=ops,
                                                            outputs=[4]), proof))


def extra_cases():
    for compact in (False, True):
        yield f"batch2-compact{int(compact)}", consecutive(64, compact=compact, batch=2)
    for mode in ("strict", "unsafe", "repair", "shared"):
        yield "fork-"+mode, branch(mode)
    for masked in (False, True):
        for second in (False, True):
            yield f"square-mask{int(masked)}-second{int(second)}", square(masked, second=second)


def examples():
    return {"sum64": consecutive(compact=True), "sum256": consecutive(256, compact=True),
            "unsafe": branch("unsafe"), "repair": branch("repair"), "shared": branch("shared")}


def audit():
    pool = upstream()
    originals = []
    for name, case in pool.items():
        result = check(name, case)
        old = validate(*legacy(case))
        if old.status != "REJECT" or "expected label" not in old.detail:
            raise AssertionError("unexpected v2 baseline")
        originals.append(result | basis_replay(case) | dict(v2=asdict(old)))

    edits = []
    for name, reg, case in trials(pool):
        result = check(name, case) | dict(removed=reg)
        if result["status"] == "ACCEPT":
            result.update(basis_replay(case))
            width = case[1]["width"]
            if name not in (SUM64, SUM256) or case != consecutive(width, compact=True):
                raise AssertionError("accepted deletion differs from Phase 23")
            result["v2"] = asdict(validate(*legacy(case)))
        edits.append(result)
    if len(edits) != CONFIG["deletions"]:
        raise AssertionError("missing mask trials")

    additional = []
    for name, case in extra_cases():
        result = check(name, case)
        if result["status"] == "ACCEPT":
            result.update(basis_replay(case))
        additional.append(result)
    small = Counter(check(name, case)["status"] for name, case in bounded())
    summary = {k: dict(Counter(r["status"] for r in group)) for k, group in
               (("originals", originals), ("deletions", edits), ("supplementary", additional))}
    summary["bounded"] = dict(small)
    return dict(summary=summary, originals=originals, deletions=edits, supplementary=additional)


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    report = audit()
    args.dest.mkdir(parents=True, exist_ok=False)
    write(args.dest / "audit.json", report)
    if args.examples:
        for name, case in examples().items():
            write_case(args.examples / name, case)
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
