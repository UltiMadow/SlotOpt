"""Matched recovery cost on a shared-prefix stream and its shuffled control."""
import argparse
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns as now

from benchmarks.phase28.report import table
from slotopt.contextual import digest
from slotopt.relayout import Prefixes, propose, recover
from slotopt.replay import load
from slotopt.validation import validate
from .design import ROOT, SPEC
from .study import flat_cases


def measure(dest):
    samples = list(flat_cases())
    original = load(ROOT/"checked/evidence.json")["records"]
    data = [(src,t,digest(src),original[k]) for k,src,t in samples]
    rng = random.Random(SPEC["seed"])
    modes = ["recover","recover-cache","check","memo","full","full-cache","full-small"]
    rows = []
    for trial in range(SPEC["rounds"]+1):
        shuffled = list(data)
        rng.shuffle(shuffled)
        for order,items in (("ordered",data),("shuffled",shuffled)):
            rng.shuffle(modes)
            for mode in modes:
                cache = Prefixes(SPEC["cache"]) if mode.endswith("cache") else None
                if mode=="full-small":
                    cache = Prefixes(8)
                work = 0
                start = now()
                for src,target,sid,record in items:
                    if mode.startswith("recover"):
                        proof = propose(src,target,cache=cache,budget=SPEC["work"])
                        if proof!=record["proof"]:
                            raise ValueError("witness changed")
                    elif mode.startswith("full"):
                        plan,_ = recover(src,target,expected_source=sid,cache=cache,budget=SPEC["work"])
                        if list(plan.ids)!=record["ids"]:
                            raise ValueError("binding changed")
                        work += plan.work
                    else:
                        verdict = validate(src,target,record["proof"],budget=SPEC["work"],
                                           strategy="memo" if mode=="memo" else "paths")
                        if verdict.status!="ACCEPT":
                            raise ValueError(verdict)
                        work += verdict.work
                elapsed = now()-start
                if trial:
                    rows.append(dict(trial=trial,order=order,mode=mode,elapsed_ns=elapsed,
                                     programs=len(items),hits=cache.hits if cache else 0,work=work))
    table(dest,rows)
    for order in ("ordered","shuffled"):
        for mode in sorted(modes):
            group = [r for r in rows if r["order"]==order and r["mode"]==mode]
            print(order,mode,round(median(r["elapsed_ns"]/r["programs"]/1000 for r in group),2),
                  median(r["hits"] for r in group))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    measure(ap.parse_args().dest)
