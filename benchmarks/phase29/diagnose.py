"""Exploratory decomposition of the primary comparison, after both runs."""
import argparse
from collections import Counter
from pathlib import Path

from benchmarks.phase28.online import identity
from benchmarks.phase28.report import classify, table
from slotopt.contextual import digest
from slotopt.replay import load
from slotopt.robust import decide
from .design import case
from .freeze import parameters, records
from .profiles import ROOT, SPEC
from .report import compare, measured


def charges(graph,p):
    """Regroup physical operations by level and rotation source register."""
    levels = graph.depths()
    rotations = Counter(o.args[0] for o in graph.ops if o.kind=="rotate")
    amounts = dict(single=0,hoisted=0,mul=0,mask=0,square=0,add=0,mixed=0)
    groups = []
    for v,count in rotations.items():
        row = p["prices"][levels[v]]
        groups.append((levels[v],count))
        if count==1:
            amounts["single"] += row["rotate"]
        else:
            amounts["hoisted"] += row["prep"]+count*row["fast"]
    for op in graph.ops:
        if op.kind=="rotate":
            continue
        a,b = levels[op.args[0]],levels[op.args[-1]]
        if op.kind=="add" and a!=b:
            amounts["mixed"] += p["mixed"][f"{a},{b}"]
        else:
            amounts[op.kind] += p["prices"][a]["mul" if op.kind=="mask" else op.kind]
    return amounts," ".join(f"{level}x{n}" for level,n in sorted(groups))


def breakdown(name,r,archive):
    src,_,_ = case(name)
    days,params = parameters(src,archive)
    _,opts = decide(src,days,**params,margin_percent=SPEC["margin_percent"])
    for k in SPEC["primary"]:
        opt = opts[k]
        plan,_ = opt.materialize(expected_source=digest(src))
        m = r["policies"][k]
        if list(plan.ids)!=m["ids"] or opt.depth!=m["depth"]:
            raise ValueError("different program")
        for i,p in enumerate(opt.profiles):
            amounts,groups = charges(plan.graph,p)
            if sum(amounts.values())!=m["online"][i]:
                raise ValueError("recount changed")
            yield dict(name=name,policy=k,scenario=i+1,depth=opt.depth,groups=groups,
                       **amounts,setup=m["setup"][i],online=sum(amounts.values()))


def deployment(name,i,r,runs):
    """Add measured search, lowering and binding to the conditional service intervals."""
    a,b = SPEC["primary"]
    keys = {p:identity(r["policies"][p]) for p in (a,b)}
    delta = compare(runs,keys[a],keys[b],SPEC["seed"]+i)
    items,intervals = [],[]
    for rep,d in enumerate(runs):
        def cost(p):
            rec = d["bind"][keys[p]]
            return d["plan"][p]+rec["lower_ns"]+rec["verify_ns"]
        extra = cost(b)-cost(a)
        mid,lo,hi = [delta[f"service_{t}_{rep}_ns"]-extra for t in ("saving","lo","hi")]
        intervals.append((mid,lo,hi))
        items.append(dict(name=name,repeat=rep,same=keys[a]==keys[b],compiler_extra_ns=extra,
                          backend_setup_extra_ns=d["setup"][keys[b]]-d["setup"][keys[a]],
                          paired_online_saving_ns=delta[f"online_saving_{rep}_ns"],
                          deployed_saving_ns=mid,lo=lo,hi=hi))
    # Count aliases separately, even when their planning costs differ.
    status = "same program" if keys[a]==keys[b] else classify(False,intervals)
    return [row | dict(status=status) for row in items]


def analyze(dest,first=ROOT/"first",repeat=ROOT/"repeat"):
    charges_rows,totals = [],[]
    archive = load(ROOT/"calibration.json")
    for i,(name,r) in enumerate(records().items()):
        p = r["policies"]
        runs = [measured(load(d/(name+".json")),p) for d in (first,repeat)]
        totals.extend(deployment(name,i,r,runs))
        if identity(p["latest"])!=identity(p["robust"]):
            charges_rows.extend(breakdown(name,r,archive))
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/"physical.csv",charges_rows)
    table(dest/"deployment.csv",totals)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--first",type=Path,default=ROOT/"first")
    ap.add_argument("--repeat",type=Path,default=ROOT/"repeat")
    args = ap.parse_args()
    analyze(args.dest,args.first,args.repeat)
