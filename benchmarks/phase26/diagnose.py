"""Small, trusted-case diagnostics. Polynomial expansion is outside the checker."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

from benchmarks.polynomials import evaluate, plus, source_maps, target_maps
from slotopt.affine import validate_affine
from slotopt.bridge import _import
from slotopt.ir import Program
from slotopt.replay import load
from slotopt.validation import validate
from .cases import CFG


def check(case, **kw):
    return (validate_affine if len(case) == 2 else validate)(*case, **kw)


def exact(case, *, trace=False):
    """All public slots, or every register for an aligned small-graph trace."""
    src, tape = case[:2]
    if len(case) == 3:
        want = source_maps(src)
        outputs = list(range(len(tape["ops"])+1)) if trace else tape["outputs"]
        return want, target_maps(src, tape | dict(outputs=outputs))
    # Compute the reference affine map directly from logical rows.
    expected = []
    for key in src["output"]:
        row = {}
        if key != "zero":
            row = {(j,): w for j, w in enumerate(src["weights"][key]) if w}
            if src["bias"][key]:
                row[()] = src["bias"][key]
        expected.append(row)
    n = len(src["weights"][0])
    prefix = dict(features=n, batch=1, input=src["input"])
    regs = target_maps(prefix, dict(ops=tape["ops"][:-1], outputs=list(range(len(tape["ops"])))))
    kind, parent, offset = tape["ops"][-1]
    if kind != "add_plain":
        raise ValueError("expected public addition")
    regs.append([plus(p, {(): c}) for p, c in zip(regs[parent], offset, strict=True)])
    return [expected], regs if trace else [regs[r] for r in tape["outputs"]]


def endpoints(op, s, width):
    kind, a, *tail = op
    if kind == "rotate":
        return [(a, (s+tail[0]) % width)]
    if kind == "add":
        return [(a, s), (tail[0], s)]
    if kind in ("mask", "mul") and tail[0][s] == 0:
        return []
    return [(a, s)]


def locate(case, reference, output, slot):
    """Trace changed values back to a changed instruction on an aligned tape."""
    old, new = reference[1], case[1]
    if (len(old["ops"]) != len(new["ops"]) or old["width"] != new["width"] or
            old["outputs"] != new["outputs"]):
        return None
    _, before = exact(reference, trace=True)
    _, after = exact(case, trace=True)
    root = new["outputs"][output], slot
    paths = {root: [root]}
    stack, causes = [root], {}
    while stack:
        r, i = stack.pop()
        if not r or before[r][i] == after[r][i]:
            continue
        a, b = old["ops"][r-1], new["ops"][r-1]
        prev, actual = (endpoints(op, i, new["width"]) for op in (a, b))
        if a != b:
            causes[r, i] = dict(register=r, slot=i, path=paths[r, i],
                                expected_reads=prev, actual_reads=actual)
        for key in actual:
            if key not in paths:
                paths[key] = paths[r, i]+[key]
                stack.append(key)
    return causes[min(causes)] if causes else None


def example(a, b):
    """Prefer a lost coefficient over a new one. Confirm a concrete discrepancy."""
    keys = sorted(a.keys() | b.keys(), key=lambda k: (k not in a, k))
    changed = [k for k in keys if a.get(k, 0) != b.get(k, 0)]
    for key in changed:
        for scalar in (1, 2, -1):
            x = {j: scalar for j in key}
            values = [evaluate(p, defaultdict(int, x)) for p in (a, b)]
            if values[0] != values[1]:
                return dict(nonzero=sorted(x.items()), expected=str(values[0]), actual=str(values[1]))
    return None


def report(case, reference=None, *, budget=CFG["budget"]):
    """Call on bounded development cases, never in the admission path."""
    v = check(case, budget=budget, strategy="memo")
    result = dict(verdict=asdict(v), effect="UNASSESSED", location=None, difference=None)
    if v.status == "UNKNOWN":
        return result
    if reference is not None and (len(reference) != len(case) or reference[0] != case[0] or
            check(reference).status != "ACCEPT"):
        raise ValueError("a checked reference for the same trusted source is required")
    try:
        tape = case[1]
        if tape["width"] > 256 or len(tape["ops"]) > 512:
            return result
        ops = tape["ops"] if len(case) == 3 else tape["ops"][:-1]
        outputs = tuple(tape["outputs"]) if len(case) == 3 else (tape["ops"][-1][1],)
        graph = Program(tape["width"], tuple(map(_import, ops)), outputs)
        if sum(op.kind == "square" for op in graph.ops) > 1:
            return result
        want, got = exact(case)
        for o, (left, right) in enumerate(zip(want, got, strict=True)):
            for s, (a, b) in enumerate(zip(left, right, strict=True)):
                if a == b:
                    continue
                k = min(k for k in a.keys() | b.keys() if a.get(k, 0) != b.get(k, 0))
                result["effect"] = "CHANGED"
                result["difference"] = dict(output=o, slot=s, monomial=k,
                                            expected=str(a.get(k, 0)), actual=str(b.get(k, 0)),
                                            example=example(a, b))
                if reference is not None:
                    result["location"] = locate(case, reference, o, s)
                return result
        result["effect"] = "EQUAL"
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return result
    return result


def read_case(d):
    source, program = [load(d/(key+".json")) for key in ("source", "program")]
    if "bias" in source:
        return source, program
    return source, program, load(d/"witness.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--budget", type=int, default=CFG["budget"])
    args = parser.parse_args()
    result = report(read_case(args.case), read_case(args.reference) if args.reference else None,
                    budget=args.budget)
    print(json.dumps(result, indent=2))
    raise SystemExit({"ACCEPT": 0, "REJECT": 1, "UNKNOWN": 2}[result["verdict"]["status"]])
