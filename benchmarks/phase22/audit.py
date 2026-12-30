"""Exact functional audit of compiler edits and pinned external conversions."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

from benchmarks.polynomials import difference
from slotopt.lowering import write_case
from slotopt.replay import load
from slotopt.validation import validate

from .design import CONFIG, record
from .freeze import files


def stale_union(one, two):
    """Reuse the sliced one-consumer prefix after appending a second consumer."""
    source, full, proof = deepcopy(two)
    if one[0]["nodes"] != source["nodes"][:3]:
        raise ValueError("the compared branch prefixes differ")
    prev, new = proof["blocks"][2]["end"], one[2]["blocks"][2]["end"]
    before, after = proof["blocks"][1]["end"], one[2]["blocks"][1]["end"]
    suffix = full["ops"][prev:]
    for op in suffix:
        for j in ((1, 2) if op[0] == "add" else (1,)):
            if op[j] == before:
                op[j] = after
            elif op[j] > prev:
                op[j] += new-prev
            else:
                raise ValueError("unexpected dependency outside this fixture")
    full["ops"] = one[1]["ops"]+suffix
    full["outputs"] = [new, len(full["ops"])]
    proof["blocks"][:3] = one[2]["blocks"]
    proof["blocks"][3]["end"] = len(full["ops"])
    return source, full, proof


def edits(case):
    yield "original", case
    for r, op in enumerate(case[1]["ops"], 1):
        kind = op[0]
        for change in (("swap", "repeat") if kind == "add" else (kind,)):
            changed = deepcopy(case)
            ins = changed[1]["ops"][r-1]
            if change == "swap":
                ins[1], ins[2] = ins[2], ins[1]
            elif change == "repeat":
                ins[2] = ins[1]
            elif kind == "square":
                ins[:] = ["add", ins[1], ins[1]]
            elif kind == "rotate":
                ins[2] = 1+ins[2] % (case[1]["width"]-1)
            elif kind == "mask":
                ins[2][0] ^= 1
            elif kind == "mul":
                ins[2][0] += 1
            else:
                raise ValueError(kind)
            yield f"{change}-r{r}", changed
    if len(case[1]["outputs"]) > 1:
        changed = deepcopy(case)
        changed[1]["outputs"].reverse()
        yield "reverse-outputs", changed
    for i, b in enumerate(case[2]["blocks"]):
        if b["tags"]:
            changed = deepcopy(case)
            tag = changed[2]["blocks"][i]["tags"][0]
            tag[0] = int(tag[0] == 0)
            yield f"stale-label-{i+1}", changed


def assess(group, name, case):
    diff = difference(*case[:2])
    verdict = validate(*case, budget=CONFIG["budget"])
    return dict(group=group, edit=name, semantic="equal" if diff is None else "different",
                status=verdict.status, detail=verdict.detail, first_difference=str(diff or ""))


def assess_external():
    from benchmarks.rotom_relayout import REVISION, Unsupported, exercise, samples
    if REVISION != CONFIG["rotom"]:
        raise ValueError("wrong revision")
    for i, spec in enumerate(samples()):
        group = f"rotom-{i}"
        try:
            base, plan = exercise(*spec)
        except Unsupported as error:
            yield dict(group=group, edit="original", semantic="unassessed", status="UNSUPPORTED",
                       detail=str(error), first_difference="")
            continue
        yield assess(group, "original", base) | dict(program=plan.program_id)
        bad = deepcopy(base)
        mask = next(ins[2] for ins in bad[1]["ops"] if ins[0] == "mask" and 1 in ins[2])
        mask[mask.index(1)] = 0
        yield assess(group, "drop-mask-bit", bad)


def audit_local(root):
    cases = {}
    for name in ("copies8", "union8", "fork8", "skip8"):
        policy = "dp" if name.startswith(("fork", "skip")) else "demand"
        case = tuple(map(load, files(root / name / policy)))
        cases[name] = case
        for label, target in edits(case):
            yield assess(name, label, target)
    bad = stale_union(cases["copies8"], cases["union8"])
    yield assess("union8", "ignore-consumer", bad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rotom", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.rotom:
        rows = list(assess_external())
    else:
        rows = list(audit_local(args.root))
        one, two = (tuple(map(load, files(args.root / name / "demand")))
                    for name in ("copies8", "union8"))
        write_case(args.output / "ignore-consumer", stale_union(one, two))
    record(args.output / "cases.json", rows)
    print(Counter((r["semantic"], r["status"]) for r in rows))
    if any((r["status"] == "ACCEPT" and r["semantic"] != "equal") or
           (r["edit"] == "original" and r["status"] not in ("ACCEPT", "UNSUPPORTED"))
           for r in rows):
        raise SystemExit("unexpected functional result")


if __name__ == "__main__":
    main()
