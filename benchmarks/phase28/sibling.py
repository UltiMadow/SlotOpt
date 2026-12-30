"""Post-hoc intervention. Change a projection layout while retaining the trusted DAG."""
import argparse
from pathlib import Path
from statistics import median

from slotopt.contextual import compatible, digest, price
from slotopt.dag import DAG
from slotopt.replay import load
from benchmarks.polynomials import difference
from .calibrate import save
from .design import checksum
from .freeze import bind
from .online import identity
from .report import classify, interval, paired, table
from .transfer import BABIES, OUT, frozen, profiles, sources
from .width_timing import run

DEST = OUT/"sibling"


def transplant(src, profile, first):
    """Pin just the first linear kernel. Every remaining node is square or add."""
    dag = DAG(src,profile,widths=BABIES)
    prefix = dag.initial
    for i in range(len(dag.stages)):
        wanted = first if i==0 else "periodic"
        c, = [c for c in dag.stages[i] if c.label()==wanted]
        prefix = dag.extend(prefix,c)
        if prefix is None:
            raise ValueError("infeasible transplant")
    triple = dag.export(prefix)
    plan = bind(triple,digest(src))
    if price(plan,profile,100).online_ns != prefix.score or difference(*triple[:2]) is not None:
        raise ValueError("invalid physical implementation")
    return dict(ids=plan.ids,depth=profile["depth"],label=prefix.label(),
                predicted_ns=prefix.score),triple


def freeze():
    originals = frozen()
    ps = profiles()
    results = {}
    def label(name):
        return originals[name]["policies"]["joint"]["layout"].split(" | ")[0]
    for name, src in sources():
        base = name.replace("pinned","residual")
        pinned = name.replace("residual","pinned")
        if label(base)==label(pinned):
            continue
        profiles_by_depth = {p["depth"]:p for p in compatible(ps,len(src["input"]))}
        options, snapshots = {}, {}
        variants = [("plain3",3,base),("converted3",3,pinned)]
        if name == base:
            variants.append(("plain2",2,base))
        for policy,d,key in variants:
            m, triple = transplant(src,profiles_by_depth[d],label(key))
            options[policy] = m
            snapshots[m["ids"][1]] = triple
        selected = "plain2" if name==base else "converted3"
        if list(options[selected]["ids"]) != originals[name]["policies"]["joint"]["ids"]:
            raise ValueError("not the original joint choice")
        results[name] = dict(source=digest(src),policies=options,artifacts=snapshots)
    return dict(code=checksum(Path(__file__)),programs=checksum(OUT/"selection.json"),
                cases=results)


def summary(records,folder):
    runs = [load(folder/f"run-{i}.json") for i in (0,1)]
    rows = []
    for i,(name,rec) in enumerate(records.items()):
        options = rec["policies"]
        ids = {p:identity(m) for p,m in options.items()}
        values = [paired(t[name],set(ids.values())) for t in runs]
        if values[0][1] != values[1][1]:
            raise ValueError("input drift")
        tests = [("plain3","converted3")]
        if "plain2" in ids:
            tests.extend([("converted3","plain2"),("plain3","plain2")])
        for a,b in tests:
            row = dict(name=name,baseline=a,candidate=b)
            intervals = []
            for rep,(times,_) in enumerate(values):
                left,right = times[ids[a]],times[ids[b]]
                delta = interval(left,right,28990+rep*100+i)
                intervals.append(delta)
                row.update({f"{key}_{rep}":v for key,v in zip(
                    ["baseline_ns","candidate_ns","paired_ns","lo_ns","hi_ns","fraction"],
                    [median(left),median(right),*delta,delta[0]/median(left)],strict=True)})
            row["online"] = classify(False,intervals)
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze",type=Path)
    ap.add_argument("--dir",type=Path,default=DEST)
    ap.add_argument("--repeat",type=int,choices=(0,1))
    args = ap.parse_args()
    if args.freeze:
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        save(args.freeze,freeze())
    else:
        frozen()
        fixed = load(DEST/"selection.json")
        if fixed["code"] != checksum(Path(__file__)) or fixed["programs"] != checksum(OUT/"selection.json"):
            raise ValueError("wrong selection")
        records = fixed["cases"]
        if args.repeat is not None:
            observed = {k:run(v,1000+i,args.repeat) for i,(k,v) in enumerate(records.items())}
            save(args.dir/f"run-{args.repeat}.json",observed)
        else:
            table(args.dir/"paired.csv",summary(records,args.dir))
