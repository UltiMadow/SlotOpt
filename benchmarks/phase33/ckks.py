"""Run only sealed full-method successes, binding the exact transported tape."""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.phase28.calibrate import runtime, save
from benchmarks.phase28.design import checksum
from slotopt.ckks import Client
from slotopt.contextual import digest
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.replay import load
from slotopt.shared import replay
from .blind import inputs, sealed
from .design import ROOT, SPEC


def measure(dest):
    env = runtime()
    if load(ROOT/"audit/summary.json")["false_accepts"]:
        raise ValueError("incorrect acceptance")
    data = inputs("held")
    records = sealed("held")
    rng = np.random.default_rng(SPEC["seed"])
    clients,values,rows = {},{},{}
    for k,item in records.items():
        if "failure" in item or item["results"]["full"]["status"]!="accepted":
            rows[k] = dict(status="unavailable")
            continue
        src,t = data[k]["src"],data[k]["target"]
        try:
            plan = replay(src,t,item["results"]["full"],expected_source=digest(src),budget=SPEC["work"])
            key = plan.graph.width,plan.graph.counts().depth
            if key not in clients:
                clients[key] = Client(*key)
            c = clients[key]
            name = k.split("/")[0]
            if name not in values:
                values[name] = rng.uniform(-.1,.1,plan.shape)
            x = values[name]
            runner = CheckedRunner(plan,c)
            out = runner(c.encrypt(plan.pack(x)))
            if out.ids!=plan.ids or out.registers!=plan.graph.outputs:
                raise ValueError("misdirected execution")
            error = check_final(c,out,plan.reference(x),SPEC["tolerance"])
            rows[k] = dict(status="OK",ids=plan.ids,input=digest(x.tolist()),depth=key[1],
                           outputs=len(out.outputs),max_abs=error)
        except Exception as e:
            rows[k] = dict(status="FAILED",error=str(e))
        print(k,rows[k]["status"],rows[k].get("error",""),flush=True)
    save(dest,dict(env=env,decisions=checksum(ROOT/"held-blind/decisions.json"),records=rows))
    if any(v["status"]=="FAILED" for v in rows.values()):
        raise ValueError("retained execution failure")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    measure(ap.parse_args().dest)
