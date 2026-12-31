"""After seal, compare against private cuts and independent semantics."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

from benchmarks.phase28.calibrate import save
from benchmarks.phase28.report import table
from benchmarks.polynomials import difference
from slotopt.replay import load
from slotopt.shared import Limit, parse
from slotopt.demand import slot_demand
from .blind import inputs, run, confirm, sealed
from .design import ROOT, SPEC


def edits(src,t,ref):
    for kind in ("shift","drop","duplicate","bypass","outputs","commute","padding","batch"):
        bad = deepcopy(t)
        ops = bad["ops"]
        if kind=="shift":
            op = next(r for r in ops if r[0]=="rotate")
            op[2] = op[2]%(t["width"]-1)+1
        elif kind=="drop":
            mask = next(r[2] for r in ops if r[0]=="mask" and any(r[2]))
            mask[mask.index(1)] = 0
        elif kind=="duplicate":
            op = next(r for r in ops if r[0]=="add")
            op[2] = op[1]
        elif kind=="bypass":
            cut = ref["cuts"][0]
            for op in ops[cut:]:
                for j in range(1,3 if op[0]=="add" else 2):
                    if op[j]==cut:
                        op[j] = 0
        elif kind=="outputs":
            bad["outputs"][:2] = reversed(bad["outputs"][:2])
        elif kind=="commute":
            op = next(r for r in ops if r[0]=="add")
            op[1],op[2] = op[2],op[1]
        elif kind=="padding":
            slots = src["outputs"][0]["slots"]
            if "zero" not in slots:
                continue
            mask = [int(k==slots.index("zero")) for k in range(t["width"])]
            ops.append(["mask",0,mask])
            ops.append(["add",bad["outputs"][0],len(ops)])
            bad["outputs"][0] = len(ops)
        else:
            if src["batch"]<2:
                continue
            ops.append(["rotate",bad["outputs"][0],1])
            bad["outputs"][0] = len(ops)
        yield kind,bad


def challenge(key,s,t,ref):
    for kind,bad in edits(s,t,ref):
        diff = difference(s,bad)
        result = run(s,bad,"full")
        yield dict(key=key,edit=kind,wrong=diff is not None,
                   output=diff[0] if diff else None,slot=diff[1] if diff else None,
                   status=result["status"],reason=result.get("reason",""))


def describe(key,method,info,ref,need):
    out = dict(key=key,method=method,status=info["status"],reason=info.get("reason",""),
               merged=ref.get("merged",0),exact=None,demanded=None,any_slots=None,
               trials=None,work=None,reordered=None)
    if info["status"]=="accepted":
        exact = info["cuts"]==ref["cuts"]
        blocks = info["evidence"]["blocks"]
        match = None
        if exact:
            match = all(b["slots"][j]==slots[j] for r,b,slots in
                        zip(ref["cuts"],blocks,ref["layouts"],strict=True) for j in need[r])
        out.update(exact=exact,demanded=match,any_slots=sum(b["slots"].count("any") for b in blocks),
                   trials=info["trials"],work=info["work"],
                   reordered=info["mapping"]!=list(range(len(info["mapping"]))))
    return out


def totals(rows):
    accepted = [r for r in rows if r["status"]=="accepted"]
    paired = Counter(r["key"].split("/")[0] for r in accepted)
    return dict(attempts=len(rows),statuses=dict(Counter(r["status"] for r in rows)),
                both=sum(x==2 for x in paired.values()),exact=sum(r["exact"] for r in accepted),
                matched=sum(r["demanded"] is True for r in accepted),
                reordered=sum(r["reordered"] for r in accepted))


def overlaps(records):
    dev = sealed("dev")
    result = {}
    for field in ("topology","interface","source","expression"):
        def values(data):
            return {v["signatures"][field] for v in data.values() if "signatures" in v}
        held = values(records)
        result[field] = dict(unique=len(held),shared_with_dev=len(held & values(dev)))
    return result


def evaluate(split,dest):
    records = sealed(split)
    cases = inputs(split)
    if list(records)!=list(cases):
        raise ValueError("decisions incomplete")
    private = load(ROOT/split/"reference.json")
    rows,mutations = [],[]
    for key,row in records.items():
        if "failure" in row:
            for mode in (*SPEC["methods"],"given"):
                rows.append(describe(key,mode,dict(status="input_failure",reason=row["failure"]),{},[]))
            continue
        ref = private[key]
        s,t = cases[key]["src"],cases[key]["target"]
        need = slot_demand(parse(s,t,Limit()))
        given = run(s,t,"given",ref["cuts"])
        for mode,item in (row["results"]|dict(given=given)).items():
            confirm(s,t,item)
            rows.append(describe(key,mode,item,ref,need))
        mutations.extend(challenge(key,s,t,ref))
    wrong = [m for m in mutations if m["wrong"] and m["status"]=="accepted"]
    summary = dict(methods={m:totals([r for r in rows if r["method"]==m])
                            for m in (*SPEC["methods"],"given")},
                   overlaps=overlaps(records),changes=sum(r["wrong"] for r in mutations),
                   edits=len(mutations),false_accepts=len(wrong))
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/"coverage.csv",rows)
    table(dest/"mutations.csv",mutations)
    save(dest/"summary.json",summary)
    print(summary)
    if wrong:
        raise ValueError("wrong result accepted, suspend conclusions")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split",choices=["dev","held"])
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    evaluate(args.split,args.dest)
