"""Rebuild boundary receipts and challenge their trust assumptions."""
import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

import numpy as np

from benchmarks.phase28.calibrate import save
from benchmarks.phase28.report import table
from benchmarks.phase30.design import corpus, family
from benchmarks.phase30.online import smoke_cases
from benchmarks.phase30.study import frozen
from benchmarks.polynomials import difference
from slotopt.absorption import distribute, reads, subsets
from slotopt.absorption.evidence import compare, replay
from slotopt.contextual import digest
from slotopt.dag import source_for
from slotopt.validation import validate


def mutations():
    src = corpus()["twins-dense-8-1"]
    base,_,_,full = [t for _,t in smoke_cases(src)]
    bad = deepcopy(full)
    op = next(op for op in bad[1]["ops"] if op[0]=="rotate")
    op[2] += 1
    yield "offset",bad,"wrong"
    bad = deepcopy(full)
    w = next(op for op in bad[1]["ops"] if op[0]=="mul")[2]
    w[next(i for i,v in enumerate(w) if v)] = 0
    yield "term",bad,"wrong"
    bad = deepcopy(full)
    bad[1]["outputs"].pop()
    yield "missing-public",bad,"interface"
    bad = deepcopy(full)
    bad[1]["outputs"].reverse()
    yield "reordered",bad,"wrong"
    bad = deepcopy(full)
    b = bad[2]["blocks"][1]
    data = {}
    for vector in b["tags"]:
        for i,label in enumerate(vector):
            if label:
                row,col = divmod(label-1,8)
                coeff = src["nodes"][1]["weights"][row][col]
                if coeff in data and data[coeff][2]!=label:
                    other,pos,prev = data[coeff]
                    other[pos],vector[i] = label,prev
                    break
                data[coeff] = (vector,i,label)
        else:
            continue
        break
    yield "equal-weight-label",bad,"evidence"
    bad = deepcopy(base)
    bad[2]["blocks"][0]["slots"][8] = "any"
    yield "false-copy",bad,"evidence"
    bad = deepcopy(full)
    add = next(op for op in bad[1]["ops"] if op[0]=="add")
    add[1],add[2] = add[2],add[1]
    yield "commute",bad,"same"
    w = np.arange(1,65).reshape(8,8)
    batch = source_for(8,2,[("square",0),(w,1),(w.T,1)],[2,3])
    bad = smoke_cases(batch)[-1][1]
    next(op for op in bad[1]["ops"] if op[0]=="rotate")[2] += 1
    yield "batch",bad,"wrong"
    residual = corpus()["skip-dense-8-1"]
    dag = family(residual)
    bad = dag.export(next(dag.enumerate_paths()))
    add = bad[1]["ops"][-1]
    add[2] = add[1]
    yield "lost-bypass",bad,"wrong"
    src = source_for(2,1,[(np.eye(2,dtype=int),0)],[1])
    src["outputs"][0]["slots"][-1] = "zero"
    boundary = list(src["outputs"][0]["slots"])
    target = dict(version=1,width=8,ops=[["mask",0,[1]*7+[0]]],outputs=[1])
    proof = dict(version=2,blocks=[dict(end=1,slots=boundary,tags=[])])
    yield "padding",deepcopy((src,target,proof)),"same"
    proof["blocks"][0]["slots"][-1] = "any"
    yield "public-any",(src,target,proof),"evidence"


def challenges():
    rows = []
    for name,triple,kind in mutations():
        verdict = validate(*triple)
        unequal = len(triple[1]["outputs"])!=len(triple[0]["outputs"])
        changed = unequal or difference(*triple[:2]) is not None
        if (changed!=(kind in ("wrong","interface"))
                or verdict.status!=("ACCEPT" if kind=="same" else "REJECT")):
            raise ValueError((name,kind,changed,verdict))
        rows.append(dict(name=name,kind=kind,changed=changed,status=verdict.status,detail=verdict.detail))
    return rows


def study(dest):
    records = frozen()
    rows = []
    example = None
    for name,src in corpus().items():
        sid = digest(src)
        d = family(src)
        count,edges,work,trace,paths = 0,0,0,0,0
        receipts = []
        for path in d.enumerate_paths():
            raw = d.export(path)
            for edit in subsets(reads(raw)):
                if not edit:
                    continue
                new = distribute(raw,edit)
                r = compare(raw,new,edit,expected_source=sid)
                if difference(*new[:2]) is not None:
                    raise ValueError("exact disagreement")
                if name=="twins-dense-8-1" and len(edit)==1 and example is None:
                    example = r
                receipts.append(digest(r))
                count += 1
                edges += len(edit)
                work += r["after"]["validation"]
                trace += r["after"]["trace"]
                paths += sum(b["paths"] for b in r["after"]["blocks"])
        if count!=records[name]["rewritten"] or edges!=records[name]["normalized"]:
            raise ValueError("incomplete origin study")
        rows.append(dict(name=name,programs=count,edges=edges,validation=work,trace=trace,
                         occurrences=paths,receipt_digest=digest(receipts)))
        print(name,count,paths,flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/"origins.csv",rows)
    save(dest/"mutations.json",challenges())
    save(dest/"example.json",example)


def timing(dest):
    rows = []
    for n in (8,16,32):
        src = corpus()[f"twins-dense-{n}-1"]
        pairs = smoke_cases(src)
        original = pairs[0][1]
        items = [(nodes,t,compare(original,t,nodes,expected_source=digest(src)))
                 for nodes,t in pairs[1:]]
        for i in range(10):
            for kind in (("repeated","mixed") if i%2 else ("mixed","repeated")):
                choice = [items[0]]*3 if kind=="repeated" else items
                for nodes,t,r in choice:
                    start = now()
                    out = replay(original,t,nodes,r,expected_source=digest(src))
                    elapsed = now()-start
                    if i:
                        rows.append(dict(n=n,trial=i,kind=kind,nodes=str(nodes),total_ns=elapsed,
                                         trace=out["after"]["trace"]))
    table(dest,rows)
    for n in (8,16,32):
        print(n,[round(median(r["total_ns"] for r in rows if r["n"]==n and r["kind"]==k)/1e6,3)
                 for k in ("repeated","mixed")])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--timing",action="store_true")
    args = ap.parse_args()
    (timing if args.timing else study)(args.dest)
