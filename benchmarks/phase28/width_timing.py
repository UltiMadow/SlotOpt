"""Supplemental encrypted comparison. Reuse ciphertexts only within a context."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns as clock

import numpy as np

from slotopt.ckks import Client
from slotopt.execution import CheckedRunner
from slotopt.execute import check_final
from slotopt.replay import load
from .calibrate import SPEC, save
from .freeze import bind
from .online import identity
from .report import classify, interval, paired, table
from .transfer import OUT, frozen


def run(record, index, rep):
    palette = {identity(v):v for v in record["policies"].values()}
    plans = {}
    clients = {}
    for key, meta in palette.items():
        p = bind(record["artifacts"][meta["ids"][1]],record["source"])
        if list(p.ids) != meta["ids"]:
            raise ValueError("unbound program")
        plans[key] = p
        d = meta["depth"]
        if d not in clients:
            clients[d] = Client(p.graph.width,d)
    base = next(iter(plans.values()))
    runners = {k:CheckedRunner(p,clients[palette[k]["depth"]]) for k,p in plans.items()}
    rng = np.random.default_rng(28091+index)
    order = list(plans)
    order_rng = random.Random(28111+rep*1000+index)
    samples = []
    for i in range(-1,SPEC["rounds"]):
        x = rng.uniform(-SPEC["bound"], SPEC["bound"],base.shape)
        want = base.reference(x)
        ciphertexts = {d:c.encrypt(base.pack(x)) for d,c in clients.items()}
        order_rng.shuffle(order)
        for j,k in enumerate(order):
            plan, runner, d = plans[k], runners[k], palette[k]["depth"]
            ct = ciphertexts[d]
            start = clock()
            result = runner(ct)
            ns = clock()-start
            if result.ids != plan.ids or result.registers != plan.graph.outputs:
                raise ValueError("wrong execution")
            error = check_final(clients[d], result, want, SPEC["tolerance"])
            samples.append(dict(pair=i,key=k,position=j,input_id=sha256(x.tobytes()).hexdigest(),
                                elapsed_ns=ns,max_abs=error))
            del result
    paired(samples,set(palette))
    return samples


def summary(records, folder):
    runs = [load(folder/f"run-{r}.json") for r in (0,1)]
    rows = []
    for i,(name,rec) in enumerate(records.items()):
        options = rec["policies"]
        keys = {identity(m) for m in options.values()}
        values = [paired(t[name],keys) for t in runs]
        if values[0][1] != values[1][1]:
            raise ValueError("inputs changed")
        a,b = [identity(options[k]) for k in ("shallow","joint")]
        row = dict(name=name,shallow_depth=options["shallow"]["depth"],
                   joint_depth=options["joint"]["depth"], shallow_key=a,joint_key=b)
        intervals = []
        for r,(times,_) in enumerate(values):
            delta = interval(times[a], times[b], 28091+100*r+i)
            intervals.append(delta)
            for key in options:
                row[f"{key}_ns_{r}"] = median(times[identity(options[key])])
            row.update({f"{k}_{r}":v for k,v in zip(("paired_ns","lo_ns","hi_ns","fraction"),
                       [*delta,delta[0]/median(times[a])],strict=True)})
        row["online"] = classify(a==b,intervals)
        rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=OUT)
    ap.add_argument("--repeat",type=int,choices=(0,1))
    args = ap.parse_args()
    records = frozen()
    if args.repeat is not None:
        data = {}
        for i,(name,rec) in enumerate(records.items()):
            data[name] = run(rec,i,args.repeat)
            print(name, len(data[name]), flush=True)
        save(args.dest/f"run-{args.repeat}.json",data)
    else:
        summary_rows = summary(records,args.dest)
        table(args.dest/"paired.csv",summary_rows)
        print(Counter(r["online"] for r in summary_rows))
