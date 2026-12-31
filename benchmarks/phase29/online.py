"""Paired checks on the frozen decisions. Workers own their OpenFHE contexts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns as now

import numpy as np

from benchmarks.phase28.calibrate import save
from benchmarks.phase28.design import checksum
from benchmarks.phase28.online import identity, prepare
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.contextual import digest, optimize
from slotopt.execute import check_final
from slotopt.robust import decide, search
from .design import case, inputs
from .freeze import parameters, selection
from .profiles import ROOT, SPEC


def planning(src,days,params,policies,rng):
    trials = []
    order = ["latest","robust"]
    for i in range(SPEC["planning"]):
        rng.shuffle(order)
        for k in order:
            t = now()
            if k=="latest":
                opt = optimize(src,days[-1],widths=params["widths"],calls=SPEC["calls"],
                               limit=SPEC["limit"])
                d = opt.profile["depth"]
            else:
                opt = search(src,days,**params).choose()
                d = opt.depth
            elapsed = now()-t
            if d!=policies[k]["depth"] or opt.path.label()!=policies[k]["label"]:
                raise ValueError("planning changed")
            trials.append(dict(policy=k,trial=i,search_ns=elapsed))
    return trials


def bind_all(src,days,params,record):
    sid = digest(src)
    if sid!=record["source"]:
        raise ValueError("source mismatch")
    front,choices = decide(src,days,**params,margin_percent=SPEC["margin_percent"])
    if list(front.ideal)!=record["ideal"] or list(choices)!=SPEC["policies"]:
        raise ValueError("selection mismatch")
    bound,prep = {},[]
    for label,opt in choices.items():
        m = record["policies"][label]
        k = identity(m)
        if (opt.depth!=m["depth"] or opt.path.label()!=m["label"]
                or list(opt.costs)!=m["total"]):
            raise ValueError("unexpected selection")
        if k not in bound:
            start = now()
            triple = opt.dag.export(opt.path)
            cut = now()
            bound[k] = VerifiedPlan.from_case(triple,expected_source=sid,budget=SPEC["budget"])
            end = now()
            prep.append(dict(key=k,lower_ns=cut-start,verify_ns=end-cut))
        if list(bound[k].ids)!=m["ids"]:
            raise ValueError("unexpected verified snapshot")
    return bound,prep


def trial(index,rep):
    archive,records = selection()
    name = list(records)[index]
    record = records[name]
    src,tokens,ref = case(name)
    days,params = parameters(src,archive)
    policies = record["policies"]
    rng = random.Random(SPEC["seed"]+1000*rep+index)
    plans,bindings = bind_all(src,days,params,record)
    trials = planning(src,days,params,policies,rng)
    depth = {identity(m):m["depth"] for m in policies.values()}
    order = list(plans)
    width = len(src["input"])
    setup = []
    for i in range(SPEC["setup"]):
        rng.shuffle(order)
        for k in order:
            plan = plans[k]
            start = now()
            c = Client(width,depth[k])
            t1 = now()
            c.ensure_keys(plan.graph)
            t2 = now()
            runner = prepare(c,plan)
            end = now()
            setup.append(dict(key=k,trial=i,context_ns=t1-start,keys_ns=t2-t1,
                              prepare_ns=end-t2,total_ns=end-start))
            del c,runner
    base = next(iter(plans.values()))
    clients = {d:Client(width,d) for d in sorted(set(depth.values()))}
    runners = {k:prepare(clients[depth[k]],plan) for k,plan in plans.items()}
    samples = []
    for pair,x in enumerate(inputs(name,src,tokens),start=-1):
        expected = base.reference(x) if ref is None else ref(x)
        encrypted = {d:c.encrypt(base.pack(x)) for d,c in clients.items()}
        fingerprint = sha256(x.tobytes()).hexdigest()
        rng.shuffle(order)
        for position,k in enumerate(order):
            d = depth[k]
            fn,ct = runners[k],encrypted[d]
            start = now()
            run = fn(ct)
            elapsed = now()-start
            if run.ids!=plans[k].ids or run.registers!=plans[k].graph.outputs:
                raise ValueError("misdirected execution")
            err = check_final(clients[d],run,expected,SPEC["tolerance"])
            samples.append(dict(key=k,pair=pair,position=position,input_id=fingerprint,
                                elapsed_ns=elapsed,max_abs=err))
            del run
    return dict(name=name,status="OK",planning=trials,bindings=bindings,setup=setup,samples=samples)


def collect(folder,rep):
    _,records = selection()
    folder.mkdir(parents=True,exist_ok=False)
    status = {}
    for index,name in enumerate(records):
        args = [sys.executable,"-m","benchmarks.phase29.online",str(folder),
                "--repeat",str(rep),"--worker",str(index)]
        try:
            p = subprocess.run(args,capture_output=True,text=True,timeout=600)
            if p.returncode:
                raise RuntimeError(f"worker {p.returncode} {p.stderr[-1200:]}")
            result = json.loads(p.stdout)
            if result["name"]!=name:
                raise ValueError("wrong worker case")
        except (ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
            result = dict(name=name,status="FAILED",error=str(exc))
        save(folder/(name+".json"),result)
        status[name] = result["status"]
        print(name,status[name],result.get("error",""),flush=True)
    save(folder/"run.json",dict(repeat=rep,python_env=Path(sys.prefix).name,
                                selection=checksum(ROOT/"selection.json"),status=status))
    if "FAILED" in status.values():
        raise SystemExit("failed case retained, stop conclusions")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--repeat",type=int,required=True,choices=[0,1])
    ap.add_argument("--worker",type=int)
    args = ap.parse_args()
    if args.worker is None:
        collect(args.folder,args.repeat)
    else:
        print(json.dumps(trial(args.worker,args.repeat),allow_nan=False))
