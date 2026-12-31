"""Checked execution of frozen changes plus shared, partial and full smoke tests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns as now

import numpy as np

from benchmarks.phase28.calibrate import runtime, save
from benchmarks.phase28.online import prepare
from benchmarks.phase28.report import classify, interval, paired
from slotopt.absorption import distribute, reads, subsets
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.replay import load
from .design import ROOT, SPEC, checksum, corpus, family
from .study import bind, frozen, rebuild


def smoke_cases(src):
    d = family(src)
    for path in d.enumerate_paths():
        base = d.export(path)
        r = reads(base)
        if len(r)==2 and r[2].route==r[3].route:
            return [(edit,distribute(base,edit)) for edit in subsets(r)]
    raise ValueError("no shared pair")


def run_smoke(src):
    c = Client(len(src["input"]),3)
    x = np.random.default_rng(SPEC["seed"]).uniform(-.05,.05,(src["features"],1))
    rows = []
    for edit,triple in smoke_cases(src):
        plan = bind(src,triple)
        runner = prepare(c,plan)
        ct = c.encrypt(plan.pack(x))
        run = runner(ct)
        if run.ids!=plan.ids or run.registers!=plan.graph.outputs:
            raise ValueError("smoke dispatch mismatch")
        err = check_final(c,run,plan.reference(x),SPEC["tolerance"])
        counts = plan.graph.counts()
        rows.append(dict(edit=edit,ids=plan.ids,masks=counts.masks,products=counts.products,
                         depth=counts.depth,max_abs=err))
    return rows


def paired_trial(src,opts,rep):
    names = ["original","extended"]
    rng = random.Random(SPEC["seed"]+rep)
    gen = np.random.default_rng(SPEC["seed"])
    plans = {k:rebuild(src,opts[k])[0] for k in names}
    width = len(src["input"])
    depths = {k:opts[k]["depth"] for k in names}
    setup = {k:[] for k in names}
    for _ in range(SPEC["setup"]):
        rng.shuffle(names)
        for k in names:
            t = now()
            c = Client(width,depths[k])
            runner = prepare(c,plans[k])
            setup[k].append(now()-t)
            del c,runner
    clients = {d:Client(width,d) for d in sorted(set(depths.values()))}
    runners = {k:prepare(clients[depths[k]],plans[k]) for k in names}
    samples = []
    base = plans["original"]
    for i in range(-1,SPEC["rounds"]):
        x = gen.uniform(-.05,.05,base.shape)
        ref = base.reference(x)
        cts = {d:c.encrypt(base.pack(x)) for d,c in clients.items()}
        rng.shuffle(names)
        for pos,k in enumerate(names):
            d = depths[k]
            t = now()
            run = runners[k](cts[d])
            elapsed = now()-t
            if run.ids!=plans[k].ids or run.registers!=plans[k].graph.outputs:
                raise ValueError("paired dispatch mismatch")
            samples.append(dict(key=k,pair=i,position=pos,input_id=sha256(x.tobytes()).hexdigest(),
                                elapsed_ns=elapsed,max_abs=check_final(clients[d],run,ref,SPEC["tolerance"])))
    times,_ = paired(samples,set(names))
    delta = median(setup["original"])-median(setup["extended"])
    ci = interval(times["original"],times["extended"],SPEC["seed"])
    return dict(samples=samples,setup=setup,online=ci,service=[x*SPEC["calls"]+delta for x in ci])


def collect(dest):
    env = runtime()
    records = frozen()
    smoke,changes = {},{}
    def run(*args):
        cmd = [sys.executable,"-m","benchmarks.phase30.online",str(dest),"--worker",*args]
        return json.loads(subprocess.check_output(cmd,timeout=240))
    for name,r in records.items():
        if name.startswith("twins-dense-") and name.endswith("-1"):
            smoke[name] = run(name,"smoke","0")
        for mode in ("flexible","fixed"):
            a,b = (r[mode][k] for k in ("original","extended"))
            if (a["depth"],a["ids"][1])!=(b["depth"],b["ids"][1]):
                trials = [run(name,mode,str(i)) for i in range(2)]
                changes[name+"/"+mode] = dict(trials=trials,
                    status=classify(False,[t["service"] for t in trials]))
    save(dest,dict(env=env,selection=checksum(ROOT/"design/selection.json"),
                   smoke=smoke,changes=changes))
    print("smoke",len(smoke),"changed",len(changes))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--worker",nargs=3)
    args = ap.parse_args()
    if args.worker:
        name,mode,rep = args.worker
        src = corpus()[name]
        result = run_smoke(src) if mode=="smoke" else paired_trial(src,frozen()[name][mode],int(rep))
        print(json.dumps(result,allow_nan=False))
    else:
        collect(args.dest)
