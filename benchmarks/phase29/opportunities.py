"""Post-hoc structural survey for planning follow-up work. No new timing claims."""
import argparse
from pathlib import Path

from benchmarks.phase28.online import identity
from benchmarks.phase28.report import table
from slotopt.contextual import digest
from slotopt.demand import slot_demand
from slotopt.replay import load
from slotopt.robust import decide
from .design import case
from .freeze import parameters, records
from .profiles import ROOT, SPEC


def describe(plan):
    graph = plan.graph
    need = slot_demand(graph)
    cuts = [i for i in plan.ends if i not in graph.outputs]
    free = [graph.width-len(need[i]) for i in cuts]
    masks = [i for i,op in enumerate(graph.ops,1) if op.kind=="mask"]
    clear = [i for i in masks if all(graph.ops[i-1].weights[j]==1 for j in need[i])]
    return dict(masks=len(masks),erasable=len(clear),cuts=len(cuts),partial=sum(v>0 for v in free),
                unused=sum(free),positions=len(cuts)*graph.width,
                detail=" ".join(f"r{i}={v}/{graph.width}" for i,v in zip(cuts,free,strict=True)))


def survey(dest):
    rows = []
    archive = load(ROOT/"calibration.json")
    for name,r in records().items():
        src,_,_ = case(name)
        days,params = parameters(src,archive)
        _,opts = decide(src,days,**params,margin_percent=SPEC["margin_percent"])
        seen = set()
        for label,opt in opts.items():
            metadata = r["policies"][label]
            k = identity(metadata)
            if k in seen:
                continue
            plan,_ = opt.materialize(expected_source=digest(src))
            if list(plan.ids)!=metadata["ids"] or opt.depth!=metadata["depth"]:
                raise ValueError("unexpected program")
            rows.append(dict(name=name,group=r["group"],key=k,**describe(plan)))
            seen.add(k)
    table(dest,rows)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    survey(ap.parse_args().dest)
