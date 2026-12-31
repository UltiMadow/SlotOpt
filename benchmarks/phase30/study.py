"""Audit the complete declared family before any application timing."""
import argparse
from pathlib import Path

from benchmarks.phase25.cases import cases
from benchmarks.phase28.calibrate import save
from benchmarks.phase28.report import table
from benchmarks.polynomials import difference
from slotopt.absorption import distribute, reads, subsets
from slotopt.bridge import VerifiedPlan
from slotopt.contextual import digest, optimize, price
from slotopt.reductions import search as sum_search
from slotopt.replay import load
from .design import ROOT, SPEC, checksum, corpus, direct_offsets, family, lock, normalized, prices


def best(pool):
    return min(pool,key=lambda x:(x["ns"],bool(x["edit"]),x["depth"],x["index"]))


def bind(src,triple):
    return VerifiedPlan.from_case(triple,expected_source=digest(src),budget=SPEC["budget"])


def rebuild(src,item):
    dag = family(src)
    path = next(p for i,p in enumerate(dag.enumerate_paths()) if i==item["index"])
    triple = distribute(dag.export(path),item["edit"])
    plan = bind(src,triple)
    if list(plan.ids)!=item["ids"]:
        raise ValueError("winner replay mismatch")
    return plan,triple


def evaluate(src):
    dag,ps = family(src),prices(src)
    seen,rows,base,rewritten,ledger = {},[],set(),set(),[]
    eligible,partial,normalized_count,proposed = 0,0,0,0
    for idx,path in enumerate(dag.enumerate_paths()):
        raw = dag.export(path)
        targets = reads(raw)
        expected = {i for i,c in enumerate(path.choices,1) if c.edge and c.edge.src.startswith("shift")}
        if set(targets)!=expected:
            raise ValueError("failed route recovery")
        eligible += bool(targets)
        for edit in subsets(targets):
            proposed += 1
            partial += 0<len(edit)<len(targets)
            triple = distribute(raw,edit)
            key = tuple(digest(doc) for doc in triple[1:])
            if key not in seen:
                plan = bind(src,triple)
                if difference(*triple[:2]) is not None:
                    raise ValueError("public output polynomial mismatch")
                costs = [(p["depth"],price(plan,p,SPEC["calls"]).total_ns)
                         for p in ps if plan.graph.counts().depth<=p["depth"]]
                if not costs:
                    raise ValueError("unsupported rewritten context")
                seen[key] = list(plan.ids),costs,plan.graph.counts().masks
            ids,costs,masks = seen[key]
            for node in edit:
                if normalized(triple,node)!=direct_offsets(src["nodes"][node-1]["weights"]):
                    raise ValueError("different aggregate offset coefficients")
                normalized_count += 1
            (rewritten if edit else base).add(ids[1])
            for depth,ns in costs:
                entry = dict(index=idx,edit=list(edit),ids=ids,depth=depth,ns=ns,
                             routes=sorted(targets),masks=masks,label=path.label())
                rows.append(entry)
                ledger.append((idx,edit,ids[1:],depth,ns))
    def compare(fixed):
        pool = [v for v in rows if not fixed or v["depth"]==3]
        old = [v for v in pool if not v["edit"]]
        opt = optimize(src,ps[-1:] if fixed else ps,calls=SPEC["calls"],widths=SPEC["widths"])
        winner,_ = opt.materialize(expected_source=digest(src))
        previous = next(v for v in old if v["ids"]==list(winner.plan.ids)
                        and v["depth"]==winner.cost.depth)
        if min(v["ns"] for v in old)!=previous["ns"] or previous["ns"]!=opt.score:
            raise ValueError("independent DAG optimum differs")
        direct = best(v for v in old if not v["masks"])
        explicit = best(v for v in old if v["routes"])
        after = best(v for v in pool if v["index"]==previous["index"])
        joint = best(pool)
        if joint["ns"]==previous["ns"]:
            joint = previous
        return dict(direct=direct,explicit=explicit,original=previous,post=after,
                    extended=joint,absorbed=best(v for v in pool if v["edit"]))
    return dict(source=digest(src),paths=idx+1,eligible=eligible,proposed=proposed,
                partial=partial,checked=len(seen),base=len(base),rewritten=len(rewritten),
                overlap=len(base & rewritten),normalized=normalized_count,ledger=digest(ledger),
                deployments=len({(r["ids"][1],r["depth"]) for r in rows}),
                flexible=compare(False),fixed=compare(True))


def controls():
    result = {}
    for name,case in cases()[0].items():
        opts = sum_search(case).winners
        for policy in ("F","J"):
            if difference(*opts[policy].case[:2]) is not None:
                raise ValueError("Rotom reduction regression")
        result[name] = {k:opts[k].plan.program_id for k in ("S","F","J")}
    return result


def summary(data):
    rows = []
    for name,r in data.items():
        line = dict(name=name,**{k:v for k,v in r.items() if type(v) is int})
        for mode in ("flexible","fixed"):
            modes = r[mode]
            for k,v in modes.items():
                line[mode+"_"+k+"_ns"] = v["ns"]
            line[mode+"_win"] = modes["extended"]["ns"]<modes["original"]["ns"]
            line[mode+"_missed"] = modes["extended"]["ns"]<modes["post"]["ns"]
        rows.append(line)
    return rows


def freeze(dest):
    data = {}
    for name,src in corpus().items():
        data[name] = evaluate(src)
        r = data[name]
        print(name,r["checked"],r["flexible"]["extended"]["edit"],flush=True)
    result = dict(lock=lock(),cases=data,rotom=controls())
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"selection.json",result)
    table(dest/"study.csv",summary(data))
    with (dest/"selected.sha256").open("x") as f:
        f.write(checksum(dest/"selection.json")+"\n")


def frozen():
    folder = ROOT/"design"
    path = folder/"selection.json"
    if checksum(path)!=(folder/"selected.sha256").read_text().strip():
        raise ValueError("selection changed")
    record = load(path)
    if record["lock"]!=lock() or list(record["cases"])!=list(corpus()):
        raise ValueError("different design")
    return record["cases"]


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    freeze(ap.parse_args().dest)
