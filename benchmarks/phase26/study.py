"""Development audit. Regenerate separately from external capture and timings."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path

from benchmarks.phase24.cases import WEIGHTED, block, linear, source
from slotopt.bridge import VerifiedPlan
from slotopt.lowering import write_case
from slotopt.replay import load
from .cases import CFG, DATA, inventory
from .diagnose import check, exact, report


def fanout(count, width=32):
    """Many sibling blocks share a nonzero full-width reduction tree."""
    ops, blocks, nodes, outputs, registers = [], [], [], [], []
    x, step = 0, 1
    while step < width:
        ops += [["rotate", x, step], ["add", x, len(ops)+1]]
        x, step = len(ops), step*2
    slots = [0]+["zero"]*(width-1)
    for _ in range(count):
        ops.append(["mask", x, [1]+[0]*(width-1)])
        registers.append(len(ops))
        nodes.append(linear(0, [[1]*width]))
        outputs.append(dict(node=len(nodes), slots=list(slots)))
        blocks.append(block(len(ops), list(slots)))
    src = source(list(range(width)), width, 1, nodes, slots)
    src["outputs"] = outputs
    return src, dict(version=1, width=width, ops=ops, outputs=registers), dict(version=3, blocks=blocks)


def zero_dag(depth):
    ops = [["mask", 0, [0]]]+[["add", i, i] for i in range(1, depth+1)]
    src = source([0], 1, 1, [linear(0, [[0]])], [0])
    return (src, dict(version=1, width=1, ops=ops, outputs=[len(ops)]),
            dict(version=3, blocks=[block(len(ops), [0])]))


def controls():
    for n in CFG["zero_depths"]:
        yield "zero", "zero-"+str(n), zero_dag(n)
    for n in CFG["copies"]:
        yield "siblings", "siblings-"+str(n), fanout(n)
    for name in ("fork64", "fork64-reordered"):
        from .diagnose import read_case
        yield "fork", name, read_case(Path("examples/phase25")/(name+"-winner"))


def edits(case):
    """One edit per first occurrence of each opcode. Keep swaps separate."""
    seen = set()
    for r, op in enumerate(case[1]["ops"], 1):
        kind = op[0]
        if kind in seen:
            continue
        seen.add(kind)
        trial = deepcopy(case)
        inst = trial[1]["ops"][r-1]
        if kind == "rotate":
            inst[2] = inst[2] % (case[1]["width"]-1)+1
        elif kind == "add":
            inst[1], inst[2] = inst[2], inst[1]
            yield "swap", r, trial
            trial = deepcopy(case)
            trial[1]["ops"][r-1][2] = inst[2]
        elif kind == "mask":
            inst[2][inst[2].index(1) if 1 in inst[2] else 0] ^= 1
        elif kind in ("mul", "add_plain"):
            inst[2][0] += 1
        elif kind == "square":
            inst[:] = ["add", inst[1], inst[1]]
        else:
            raise ValueError(kind)
        yield kind, r, trial
    if len(case) == 3:
        for i, b in enumerate(case[2]["blocks"]):
            if b["tags"]:
                trial = deepcopy(case)
                trial[2]["blocks"][i]["tags"][0][0] += 1
                yield "label", None, trial
                break


def cases_for_diagnosis(pool):
    original = pool["split_add-16-4-2"]
    bad = deepcopy(original)
    bad[1]["ops"][6][2] = 4
    yield "wrong-rotation", original, bad
    original = pool[WEIGHTED]
    bad = deepcopy(original)
    bad[2]["blocks"][1]["tags"][0][0] += 1
    yield "same-value-label", original, bad
    original = pool["unary-sum-then-add"]
    bad = deepcopy(original)
    bad[1]["ops"][-1][2][1] += 1
    yield "padding-bias", original, bad


def evidence(case):
    # A terminal-bias check reconstructs a fixed rule without a witness file.
    return 0 if len(case) == 2 else len(json.dumps(case[2], separators=(",", ":")).encode())+1


def audit_row(group, name, case):
    budget = CFG["stress_budget"] if group in ("zero", "siblings") else CFG["budget"]
    data = dict(group=group, name=name, width=case[1]["width"], ops=len(case[1]["ops"]),
                witness_bytes=evidence(case), budget=budget)
    left, right = exact(case)
    if left != right:
        raise AssertionError("original output changed: "+name)
    for strategy in ("paths", "memo"):
        counts = {}
        v = check(case, strategy=strategy, budget=budget, stats=counts)
        if v.status != "ACCEPT" and not (group == "zero" and strategy == "paths" and v.status == "UNKNOWN"):
            raise AssertionError((name, strategy, v))
        data[strategy] = v.status
        data[strategy+"_work"] = v.work
        if strategy == "memo":
            data.update(counts)
    return data


def audit(capture):
    rows, mutations, examples, diagnostics = [], [], {}, {}
    pool = {}
    for group, name, case, reason in inventory(capture):
        if case is None:
            rows.append(dict(group=group, name=name, paths="NOT_RUN", memo="NOT_RUN", reason=reason))
            continue
        rows.append(audit_row(group, name, case))
        if len(case) == 3:
            base = VerifiedPlan.from_case(case)
            memo = VerifiedPlan.from_case(case, strategy="memo")
            if memo.ids != base.ids or memo.graph != base.graph:
                raise AssertionError("checking mode changed execution: "+name)
        pool[name] = case
        for mode, r, trial in edits(case):
            basic = check(trial)
            finding = report(trial, case)
            decision, effect = finding["verdict"]["status"], finding["effect"]
            if (basic.status != decision or effect == "UNASSESSED" or
                    (effect == "CHANGED" and decision == "ACCEPT")):
                raise AssertionError((name, mode, basic, finding))
            site = finding["location"]
            mutations.append(dict(group=group, name=name, edit=mode, instruction=r, effect=effect,
                                  status=decision, located=site["register"] if site else None,
                                  detail=finding["verdict"]["detail"]))
    for label, original, bad in cases_for_diagnosis(pool):
        diagnostics[label] = report(bad, original)
        examples[label] = bad
        examples[label+"-reference"] = original
    summary = {}
    for group, total in CFG["groups"].items():
        subset = [r for r in rows if r["group"] == group]
        if len(subset) != total or len(set(r["name"] for r in subset)) != total:
            raise ValueError("logical case count mismatch")
        summary[group] = dict(total=total, accepted=sum(r["memo"] == "ACCEPT" for r in subset))
    summary["mutations"] = dict(Counter(r["effect"]+"_"+r["status"] for r in mutations))
    changed = [r for r in mutations if r["effect"] == "CHANGED"]
    summary["changed"] = dict(total=len(changed),
                              localized=sum(r["instruction"] == r["located"] for r in changed))
    rows.extend(audit_row(g, n, c) for g, n, c in controls())
    return rows, mutations, examples, diagnostics, summary


def output_csv(path, data):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in data for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def write_example(path, case):
    if len(case) == 3:
        return write_case(path, case)
    path.mkdir(parents=True, exist_ok=False)
    for label, item in zip(("source", "program"), case, strict=True):
        (path/(label+".json")).write_text(json.dumps(item, separators=(",", ":"))+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--capture", type=Path, default=DATA/"rotom.json")
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    rows, mutations, examples, diagnostics, summary = audit(load(args.capture))
    args.dest.mkdir(parents=True, exist_ok=False)
    output_csv(args.dest/"coverage.csv", rows)
    output_csv(args.dest/"mutations.csv", mutations)
    for label, obj in (("diagnostics", diagnostics), ("summary", summary)):
        (args.dest/(label+".json")).write_text(json.dumps(obj, indent=2, sort_keys=True)+"\n")
    if args.examples:
        for name, triple in examples.items():
            write_example(args.examples/name, triple)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
