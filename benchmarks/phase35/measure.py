"""Measure automatic reconstruction and replay. Compare CKKS with the original DAG."""
import argparse
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np

from benchmarks.phase28.calibrate import runtime
from slotopt.ckks import Client
from slotopt.contextual import digest
from slotopt.execution import CheckedRunner
from slotopt.execute import check_final
from slotopt.regions import recover, replay
from slotopt.replay import load
from . import cases
from .study import table, dump


def expected(s,x):
    xs = [x]
    for node in s["nodes"]:
        a,*tail = [xs[i] for i in node["args"]]
        if node["op"]=="linear":
            y = np.asarray(node["weights"]) @ a
        elif node["op"]=="square":
            y = a*a
        else:
            y = a+tail[0]
        xs.append(y)
    return [np.array([0 if k=="zero" else xs[o["node"]].ravel()[k] for k in o["slots"]])
            for o in s["outputs"]]


def run(directory,dest):
    data = load(directory/"receipts.json")
    rng,order = np.random.default_rng(35),random.Random(35)
    rows,clients,executions = [],{},{}
    env = runtime()
    for _,key,case,_ in cases():
        if key not in data:
            continue
        s,t,_ = case
        sid,record = digest(s),data[key]
        bound = replay(s,t,record,expected_source=sid)
        plan = bound.plan
        modes = ["auto","blocks","replay"]
        times = {m:[] for m in modes}
        for trial in range(6):
            order.shuffle(modes)
            for m in modes:
                start = perf_counter_ns()
                if m=="replay":
                    b = replay(s,t,record,expected_source=sid)
                else:
                    _,b = recover(s,t,mode=m,expected_source=sid)
                elapsed = perf_counter_ns()-start
                if b.original!=sid or b.plan.program_id!=plan.program_id:
                    raise AssertionError("wrong binding")
                if trial:
                    times[m].append(elapsed)
                    rows.append(dict(key=key,trial=trial,mode=m,ns=elapsed,work=b.work))
        depth = plan.graph.counts().depth
        context = plan.graph.width,max(2,depth)
        if context not in clients:
            clients[context] = Client(*context)
        c = clients[context]
        x = rng.uniform(-.05,.05,plan.shape)
        target = expected(s,x)
        run = CheckedRunner(plan,c)(c.encrypt(plan.pack(x)))
        if run.ids!=plan.ids or run.registers!=plan.graph.outputs:
            raise ValueError("unchecked execution")
        error = check_final(c,run,target,1e-6)
        executions[key] = dict(ids=bound.ids,input=digest(x.tolist()),max_abs=error,
                               registers=run.registers,context=context,depth=depth,
                               median_ns={m:median(t) for m,t in times.items()})
    if set(executions)!=set(data):
        raise AssertionError("missing executions")
    table(dest/"times.csv",rows)
    dump(dest/"ckks.json",dict(environment=env,records=executions))
    print("executed",len(data),"max abs",max(x["max_abs"] for x in executions.values()))
    print({m:median(x["median_ns"][m] for x in executions.values())/1e6 for m in modes})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    run(args.archive,args.out)
