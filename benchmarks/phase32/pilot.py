"""Two fixed physical candidates. Measure a decision pilot on separate inputs."""
import argparse
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns as now

import numpy as np

from benchmarks.phase28.calibrate import runtime, save
from benchmarks.phase28.design import checksum
from benchmarks.phase28.report import table
from benchmarks.phase29.profiles import ROOT as HIST, scenarios
from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.contextual import digest, price
from slotopt.dag import DAG, source_for
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.replay import load
from slotopt.robust import switch, worst
from .design import ROOT, SPEC

FILE = ROOT/"pilot-design.json"
ARMS = {"periodic":(4,2),"shift2":(2,3)}


def controls():
    out = {}
    for n in (8,32):
        rng = np.random.default_rng(SPEC["seed"]+n)
        weights = [rng.choice([-2,-1,1,2],(n,n)) for _ in range(2)]
        for siblings in (1,2):
            for mixed in (0,1):
                nodes = [("square",0)]+[(w,1) for w in weights[:siblings]]
                outputs = list(range(2,siblings+2))
                if mixed:
                    nodes += [("add",r,0) for r in outputs]
                    outputs = [r+siblings for r in outputs]
                out[f"n{n}-k{siblings}-m{mixed}"] = source_for(n,1,nodes,outputs)
    return out


def compile_arm(src,arm,p):
    b,d = ARMS[arm]
    dag = DAG(src,p,widths=[b])
    path = next(path for path in dag.enumerate_paths() if all(
        c.dst=="periodic" and (c.edge is None or c.edge.src==arm) for c in path.choices))
    triple = dag.export(path)
    plan = VerifiedPlan.from_case(triple,expected_source=digest(src))
    if plan.graph.counts().depth!=d:
        raise ValueError("unexpected depth")
    return plan,triple


def model(costs):
    first = min(costs,key=lambda k:costs[k][0])
    latest = min(costs,key=lambda k:costs[k][-1])
    margin = switch(costs[first],costs[latest],margin_percent=1)
    ideal = tuple(map(min,zip(*costs.values(),strict=True)))
    return dict(latest=latest,margin=latest if margin else first,
                mean=min(costs,key=lambda k:sum(costs[k])),
                robust=min(costs,key=lambda k:(worst(costs[k],ideal),sum(costs[k]))))


def design():
    archive = load(HIST/"calibration.json")
    cases = {}
    for name,src in controls().items():
        days = scenarios(len(src["input"]),archive)
        costs,ids = {},{}
        for arm,(_,depth) in ARMS.items():
            ps = [next(p for p in day if p["depth"]==depth) for day in days]
            plan,triple = compile_arm(src,arm,ps[0])
            if difference(*triple[:2]) is not None:
                raise ValueError("bad pilot program")
            ids[arm] = list(plan.ids)
            costs[arm] = [price(plan,p,100).total_ns for p in ps]
        cases[name] = dict(source=digest(src),prices=digest(days),costs=costs,
                           ids=ids,policies=model(costs))
    return cases


def sample(name):
    record = load(FILE)[name]
    src = controls()[name]
    if digest(src)!=record["source"]:
        raise ValueError("different source")
    archive = load(HIST/"calibration.json")
    days = scenarios(len(src["input"]),archive)
    if digest(days)!=record["prices"]:
        raise ValueError("different calibration")
    idx = list(controls()).index(name)
    rng = random.Random(SPEC["seed"]+idx)
    gen = np.random.default_rng(SPEC["seed"]+idx)
    setup,plans,clients,runners = {},{},{},{}
    order = list(ARMS)
    rng.shuffle(order)
    for arm in order:
        _,depth = ARMS[arm]
        p = next(p for p in days[0] if p["depth"]==depth)
        t = now()
        plan,_ = compile_arm(src,arm,p)
        if list(plan.ids)!=record["ids"][arm]:
            raise ValueError("wrong program")
        cut = now()
        c = Client(plan.graph.width,depth)
        runners[arm] = CheckedRunner(plan,c)
        end = now()
        plans[arm],clients[arm] = plan,c
        setup[arm] = dict(compiler=cut-t,backend=end-cut,total=end-t)
    inputs = []
    def pairs(count):
        rows = []
        for _ in range(count):
            x = gen.uniform(-.05,.05,plans["periodic"].shape)
            inputs.append(digest(x.tolist()))
            ref = plans["periodic"].reference(x)
            rng.shuffle(order)
            row = {}
            for arm in order:
                c = clients[arm]
                ct = c.encrypt(plans[arm].pack(x))
                start = now()
                out = runners[arm](ct)
                elapsed = now()-start
                if out.ids!=plans[arm].ids or out.registers!=plans[arm].graph.outputs:
                    raise ValueError("incorrect dispatch")
                err = check_final(c,out,ref,SPEC["tolerance"])
                row[arm] = dict(elapsed=elapsed,error=err)
            rows.append(row)
        return rows
    start = now()
    warm = pairs(1)
    pilots = pairs(3)
    choice = winner(pilots)
    overhead = now()-start
    evaluation = pairs(15)
    return dict(inputs=inputs,setup=setup,pilot=pilots,choice=choice,overhead=overhead,
                warm=warm,evaluation=evaluation)


def typical(pairs,k):
    return median(r[k]["elapsed"] for r in pairs)


def winner(pilots):
    if len(pilots)!=3:
        raise ValueError("expected three pilot pairs")
    return min(ARMS,key=lambda k:typical(pilots,k))

def rows(designs,data):
    if set(data)!=set(designs):
        raise ValueError("incomplete pilot data")
    out = []
    for name,r in data.items():
        setup = {k:r["setup"][k]["total"] for k in ARMS}
        if any(setup[k]!=r["setup"][k]["compiler"]+r["setup"][k]["backend"] for k in ARMS):
            raise ValueError("broken setup ledger")
        if (len(r["inputs"])!=19 or len(set(r["inputs"]))!=19 or len(r["warm"])!=1
                or len(r["evaluation"])!=15 or winner(r["pilot"])!=r["choice"]):
            raise ValueError("unpaired or leaked pilot inputs")
        for pair in r["warm"]+r["pilot"]+r["evaluation"]:
            if set(pair)!=set(ARMS) or any(not 0<=v["error"]<=SPEC["tolerance"]
                                         or v["elapsed"]<=0 for v in pair.values()):
                raise ValueError("failed observation")
        elapsed = {k:typical(r["evaluation"],k) for k in ARMS}
        cost = {k:setup[k]+100*elapsed[k] for k in ARMS}
        best = min(cost.values())
        choices = designs[name]["policies"] | dict(pilot=r["choice"])
        for policy,k in choices.items():
            fee = (r["overhead"]+sum(setup.values())-setup[k]) if policy=="pilot" else 0
            out.append(dict(name=name,policy=policy,choice=k,setup_ns=setup[k],
                       extra_ns=fee,online_ns=elapsed[k],total_ns=cost[k]+fee,
                       picked_best=cost[k]==best,regret=(cost[k]+fee)/best-1))
    return out


def collect(dest):
    run = {}
    if design()!=load(FILE):
        raise ValueError("candidate or policy changed")
    for name in controls():
        args = [sys.executable,"-m","benchmarks.phase32.pilot",str(dest),"--worker",name]
        run[name] = json.loads(subprocess.check_output(args,timeout=240))
        print(name,run[name]["choice"],flush=True)
    save(dest,dict(env=runtime(),design=checksum(FILE),cases=run))


def report(dest):
    data = load(ROOT/"pilot.json")
    if data["design"]!=checksum(FILE):
        raise ValueError("design mismatch")
    records = rows(load(FILE),data["cases"])
    table(dest,records)
    for policy in ("latest","margin","mean","robust","pilot"):
        group = [r for r in records if r["policy"]==policy]
        print(policy,sum(r["picked_best"] for r in group),
              round(median(r["regret"] for r in group)*100,2),
              round(max(r["regret"] for r in group)*100,2),
              round(median(r["extra_ns"] for r in group)/1e6,2))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--worker")
    ap.add_argument("--design",action="store_true")
    ap.add_argument("--report",action="store_true")
    args = ap.parse_args()
    if args.worker:
        print(json.dumps(sample(args.worker),allow_nan=False))
    elif args.design:
        save(args.dest,design())
    elif args.report:
        report(args.dest)
    else:
        collect(args.dest)
