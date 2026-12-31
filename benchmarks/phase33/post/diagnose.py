"""Post-seal diagnostics. No modification of the frozen algorithms or corpus."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
import csv

from benchmarks.phase28.report import table
from benchmarks.polynomials import difference
from slotopt.contextual import digest
from slotopt.demand import slot_demand
from slotopt.shared import Limit,parse,replay
from slotopt.replay import load
from ..blind import inputs,run,sealed,confirm
from ..design import ROOT,SPEC
from ..evaluate import edits


def unshare(t):
    """Duplicate each rotation at its individual uses, retaining every other op."""
    ops,ids = [],{0:0}
    def reference(r):
        if r in ids:
            return ids[r]
        kind,a,k = t["ops"][r-1]
        if kind!="rotate":
            raise ValueError("missing register")
        src = reference(a)
        ops.append([kind,src,k])
        return len(ops)
    for r,(op,a,b) in enumerate(t["ops"],1):
        if op=="rotate":
            continue
        first = reference(a)
        second = reference(b) if op=="add" else b
        ops.append([op,first,second])
        ids[r] = len(ops)
    outputs = [reference(r) for r in t["outputs"]]
    return t | dict(ops=ops,outputs=outputs)


def bounds(graph):
    """Sup norm factors per slot. Error includes input and each local perturbation."""
    amp,err = [[1]*graph.width],[[1]*graph.width]
    for op in graph.ops:
        for table,delta in ((amp,0),(err,1)):
            a = table[op.args[0]]
            if op.kind=="rotate":
                v = a[op.shift:]+a[:op.shift]
            elif op.kind=="add":
                v = [x+y for x,y in zip(a,table[op.args[1]],strict=True)]
            elif op.kind=="mask":
                v = [x*m for x,m in zip(a,op.weights,strict=True)]
            else:
                raise ValueError("nonlinear operator")
            table.append([x+delta for x in v])
    return dict(peak_multiplier=max(map(max,amp)),
                output_multiplier=max(max(amp[r]) for r in graph.outputs),
                error_multiplier=max(max(err[r]) for r in graph.outputs))


def diagnose(dest):
    locked = sealed("held")
    cases = inputs("held")
    refs = load(ROOT/"held/reference.json")
    ckks = load(ROOT/"ckks.json")["records"]
    summaries,changes = [],[]
    for key,row in locked.items():
        src,t = cases[key]["src"],cases[key]["target"]
        r = row["results"]["full"]
        p = replay(src,t,r,expected_source=digest(src))
        if list(p.ids)!=ckks[key]["ids"]:
            raise ValueError("bound snapshot drift")
        other = unshare(t)
        if difference(src,other) is not None:
            raise ValueError("unsharing changed output")
        after = {}
        for method in ("common","full"):
            item = run(src,other,method)
            confirm(src,other,item)
            after[method] = item["status"]
        summaries.append(dict(key=key,original_ops=len(t["ops"]),unshared_ops=len(other["ops"]),
                    common=row["results"]["common"]["status"],unshared_common=after["common"],
                    unshared_full=after["full"],max_abs=ckks[key]["max_abs"],**bounds(p.graph)))
        need = slot_demand(parse(src,t,Limit()))
        for kind,bad in edits(src,t,refs[key]):
            if kind not in ("drop","shift") or difference(src,bad) is not None:
                continue
            delta, = [j for j,(a,b) in enumerate(zip(t["ops"],bad["ops"],strict=True),1) if a!=b]
            affected = need[delta]
            if kind=="drop":
                old = t["ops"][delta-1][2]
                new = bad["ops"][delta-1][2]
                affected = {j for j in affected if old[j]!=new[j]}
            changes.append(dict(key=key,edit=kind,register=delta,demanded_changed=len(affected)))
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/"paired.csv",summaries)
    table(dest/"equivalent.csv",changes)
    print(Counter((r["common"],r["unshared_common"],r["unshared_full"]) for r in summaries))
    print("equivalent edits",Counter((r["edit"],r["demanded_changed"]) for r in changes))
    print("bounds",[(k,min(r[k] for r in summaries),max(r[k] for r in summaries))
                    for k in ("peak_multiplier","output_multiplier","error_multiplier")])
    with (ROOT/"times.csv").open() as f:
        times = list(csv.DictReader(f))
    for family in SPEC["held"]["rotom"]+SPEC["held"]["packed"]:
        scope = [r for r in times if r["key"].startswith(family+"-")]
        print(family,[round(median(int(r["median_ns"]) for r in scope if r["method"]==m)/1e6,3)
                       for m in ("full","given")])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    diagnose(ap.parse_args().dest)
