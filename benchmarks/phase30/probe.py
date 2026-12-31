"""Exploratory comparison of forced absorption on all three dense pinned twins."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from benchmarks.phase28.calibrate import runtime, save
from benchmarks.phase28.report import classify, interval, paired
from .design import ROOT, SPEC, checksum, corpus
from .online import paired_trial
from .study import frozen


def summarize(trials):
    inputs = []
    for t in trials:
        samples,ids = paired(t["samples"],{"original","extended"})
        if tuple(t["online"])!=interval(samples["original"],samples["extended"],SPEC["seed"]):
            raise ValueError("unreproducible online interval")
        inputs.append(ids)
    if inputs[0]!=inputs[1]:
        raise ValueError("input mismatch")
    return {k:classify(False,[t[k] for t in trials]) for k in ("online","service")}


def collect(dest):
    results = {}
    for n in SPEC["features"]:
        name = f"twins-dense-{n}-1"
        trials = [json.loads(subprocess.check_output([sys.executable,"-m","benchmarks.phase30.probe",
                  str(dest),"--worker",name,str(i)],timeout=240)) for i in range(2)]
        result = summarize(trials)
        print(name,result,[round(t["online"][0]/1e6,2) for t in trials],flush=True)
        results[name] = dict(trials=trials,**result)
    save(dest,dict(env=runtime(),selection=checksum(ROOT/"design/selection.json"),cases=results))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--worker",nargs=2)
    args = ap.parse_args()
    if args.worker:
        name,rep = args.worker
        o = frozen()[name]["flexible"]
        trial = paired_trial(corpus()[name],o | dict(extended=o["absorbed"]),int(rep))
        print(json.dumps(trial,allow_nan=False))
    else:
        collect(args.dest)
