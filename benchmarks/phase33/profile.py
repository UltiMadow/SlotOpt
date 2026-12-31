"""Trial order randomized per scheduled attempt. Excludes loading and exact oracle."""
import argparse
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns as now

from benchmarks.phase28.report import table
from slotopt.replay import load
from .blind import inputs, run, sealed
from .design import ROOT, SPEC


def profile(dest):
    data = inputs("held")
    results = sealed("held")
    hints = load(ROOT/"held/reference.json")
    rng = random.Random(SPEC["seed"])
    rows = []
    for k,row in results.items():
        if "failure" in row:
            continue
        s,t = data[k]["src"],data[k]["target"]
        methods = list(SPEC["methods"])+["given"]
        values = {m:[] for m in methods}
        for trial in range(SPEC["rounds"]+1):
            rng.shuffle(methods)
            for m in methods:
                cuts = hints[k]["cuts"] if m=="given" else None
                t0 = now()
                info = run(s,t,m,cuts)
                elapsed = now()-t0
                if m!="given" and info!=row["results"][m]:
                    raise ValueError("timing changed decision")
                if trial:
                    values[m].append(elapsed)
        for m in sorted(values):
            rows.append(dict(key=k,method=m,median_ns=median(values[m]),samples=" ".join(map(str,values[m]))))
    table(dest,rows)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    profile(ap.parse_args().dest)
