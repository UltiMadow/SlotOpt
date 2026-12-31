"""Audit unannotated proposals, independent equivalence and physical changes."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path

from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.contextual import digest
from slotopt.regions import recover, replay, Unknown, NoWitness
from slotopt.shared import recover as old
from . import cases


def edits(t):
    seen = set()
    for i,ins in enumerate(t["ops"]):
        kind = ins[0]
        if kind in seen or kind=="rotate" and t["width"]<=2:
            continue
        seen.add(kind)
        changed = deepcopy(t)
        op = changed["ops"][i]
        if kind=="rotate":
            op[2] = op[2]%(t["width"]-1)+1
        elif kind=="add":
            op[1],op[2] = op[2],op[1]
            yield "swap",i+1,changed
            changed = deepcopy(t)
            changed["ops"][i][2] = op[2]
        elif kind=="mask":
            op[2][op[2].index(1) if 1 in op[2] else 0] ^= 1
        elif kind=="mul":
            op[2][next((k for k,v in enumerate(op[2]) if v),0)] += 1
        elif kind=="square":
            op[:] = ["add",op[1],op[1]]
        yield kind,i+1,changed


def attempt(s,t,mode):
    sid = digest(s)
    try:
        if mode=="legacy":
            old(s,t,expected_source=sid)
            return "accepted",None
        receipt,bound = recover(s,t,expected_source=sid,mode=mode)
        if replay(s,t,receipt,expected_source=sid).ids!=bound.ids:
            raise AssertionError("replay changed accepted IDs")
        return "accepted",receipt
    except Unknown as e:
        return "unknown "+str(e),None
    except (NoWitness,ValueError) as e:
        return "no certificate "+str(e),None


def table(p,rows):
    with p.open("x") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dump(p,obj):
    p.open("x").close()
    p.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n")


def run(dest):
    dest.mkdir()
    ledger,mutants,records = [],[],{}
    for group,key,case,reason in cases():
        row = dict(group=group,key=key,reason=reason or "",given="",legacy="",blocks="",collapse="",
                   auto="",method="")
        ledger.append(row)
        if not case:
            continue
        s,t,w = case
        if difference(s,t) is not None:
            raise AssertionError("invalid starting case")
        if w:
            VerifiedPlan.from_case(case,expected_source=digest(s))
            row["given"]="accepted"
        for mode in ("legacy","blocks","collapse","auto"):
            row[mode],record = attempt(s,t,mode)
        if record:
            records[key]=record
            row["method"]=record["method"]
        for label,index,target in edits(t):
            diff = difference(s,target)
            status,_ = attempt(s,target,"auto")
            mutants.append(dict(key=key,edit=label,reg=index,changed=diff is not None,
                                first_delta=str(diff or ""),status=status))
            if diff and status=="accepted":
                raise AssertionError((key,index,label,diff))
    table(dest/"coverage.csv",ledger)
    table(dest/"edits.csv",mutants)
    dump(dest/"receipts.json",records)
    print("approaches",Counter(r["method"] for r in ledger))
    print("changes vs accepted",Counter((r["changed"],r["status"]=="accepted") for r in mutants))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    run(ap.parse_args().out)
