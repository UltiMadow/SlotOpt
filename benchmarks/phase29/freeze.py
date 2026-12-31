"""Commit to verified snapshots and price vectors without redistributing weights."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.phase28.calibrate import save
from benchmarks.phase28.design import checksum
from benchmarks.polynomials import difference
from slotopt.contextual import digest, optimize, price
from slotopt.replay import load
from slotopt.robust import Settings, decide, search, worst
from slotopt.runtime import Prepared, Plain
from .design import case, inputs, verify
from .profiles import ROOT, SPEC, scenarios


def parameters(src,archive):
    n = src["features"]
    return scenarios(len(src["input"]),archive), dict(
        widths=SPEC["widths"][str(n)], settings=Settings(calls=SPEC["calls"],limit=SPEC["limit"]))


def oracle(src,days,params,front):
    full = search(src,days,**params,exhaustive=True)
    if (full.ideal!=front.ideal or
            worst(full.choose().costs,full.ideal)!=worst(front.choose().costs,front.ideal)
            or sum(full.choose("mean").costs)!=sum(front.choose("mean").costs)):
        raise ValueError("unmerged oracle differs")
    for group,minimum in zip(days,front.ideal,strict=True):
        point = optimize(src,group,widths=params["widths"],calls=SPEC["calls"],limit=SPEC["limit"])
        if point.score != minimum:
            raise ValueError("single-profile oracle differs")
    return dict(paths=len(full.options),visits=full.visits,point_checks=len(days))


def metadata(plan,opt,front):
    costs = [price(plan,p,SPEC["calls"]) for p in opt.profiles]
    return dict(ids=list(plan.ids),label=opt.path.label(),depth=opt.depth,
                total=list(opt.costs),online=[p.online_ns for p in costs],
                setup=[p.setup_ns for p in costs],counts=asdict(plan.graph.counts()),
                regret=float(worst(opt.costs,front.ideal)),work=plan.work)


def audit(name,archive,sid):
    src,tokens,ref = case(name)
    if digest(src)!=sid:
        raise ValueError("source changed")
    days,params = parameters(src,archive)
    front,opts = decide(src,days,**params,margin_percent=SPEC["margin_percent"])
    checks = oracle(src,days,params,front) if tokens is None else {}
    seen,policies = {},{}
    for policy,opt in opts.items():
        key = opt.depth,opt.path.choices
        if key not in seen:
            plan,triple = opt.materialize(expected_source=sid,budget=SPEC["budget"])
            if ref is None:
                if difference(*triple[:2]) is not None:
                    raise ValueError("output polynomial changed")
            else:
                model = Prepared(plan.graph,Plain())
                for x in inputs(name,src,tokens):
                    for a,b in zip(model(plan.pack(x)),ref(x),strict=True):
                        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-11)
            seen[key] = metadata(plan,opt,front)
        policies[policy] = seen[key]
    return dict(source=sid,group="generated" if ref is None else "bert",
                policies=policies,oracle=checks,ideal=front.ideal,peak=front.peak,
                visits=front.visits,pruned=front.pruned,front=[o.costs for o in front.options])


def freeze(dest):
    archive,sources = verify()
    records = {}
    for name,sid in sources.items():
        r = records[name] = audit(name,archive,sid)
        print(name,len(r["front"]),len({(v["ids"][1],v["depth"]) for v in r["policies"].values()}),
              flush=True)
    save(dest,dict(lock=checksum(ROOT/"lock.json"),cases=records))
    print(checksum(dest))
    if dest==ROOT/"selection.json":
        with (ROOT/"selected.sha256").open("x") as f:
            f.write(checksum(dest)+"\n")


def records():
    file = ROOT/"selection.json"
    if checksum(file)!=(ROOT/"selected.sha256").read_text().strip():
        raise ValueError("unexpected selection hash")
    frozen = load(file)
    if frozen["lock"]!=checksum(ROOT/"lock.json"):
        raise ValueError("lock changed")
    return frozen["cases"]


def selection():
    archive,sources = verify()
    frozen = records()
    if sources!={name:r["source"] for name,r in frozen.items()} or list(sources)!=list(frozen):
        raise ValueError("unexpected sources")
    return archive,frozen


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    freeze(ap.parse_args().dest)
