"""Checked OpenFHE execution of every recovered fork."""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.phase28.calibrate import runtime, save
from benchmarks.phase28.design import checksum
from slotopt.ckks import Client
from slotopt.contextual import digest
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.relayout import recover
from slotopt.replay import load
from .design import ROOT, SPEC
from .study import flat_cases


def smoke(dest):
    evidence = ROOT/"checked/evidence.json"
    expected = load(evidence)
    if expected["capture"]!=checksum(ROOT/"capture/flat.json"):
        raise ValueError("different capture")
    gen = np.random.default_rng(SPEC["seed"])
    c = Client(SPEC["basis"],SPEC["depth"])
    errors = {}
    for i,(name,src,t) in enumerate(flat_cases()):
        plan,_ = recover(src,t,expected_source=digest(src),budget=SPEC["work"])
        if list(plan.ids)!=expected["records"][name]["ids"]:
            raise ValueError("selection changed")
        runner = CheckedRunner(plan,c)
        inputs = [gen.uniform(-.1,.1,plan.shape)]
        if i==0:
            inputs.extend(v[:,None] for v in np.eye(SPEC["basis"]))
        errors[name] = []
        for x in inputs:
            ct = c.encrypt(plan.pack(x))
            run = runner(ct)
            if run.ids!=plan.ids or run.registers!=plan.graph.outputs:
                raise ValueError("wrong public results")
            err = check_final(c,run,plan.reference(x),SPEC["tolerance"])
            errors[name].append(err)
    save(dest,dict(env=runtime(),evidence=checksum(evidence),errors=errors))
    print(sum(map(len,errors.values())),"executions, max error",max(map(max,errors.values())))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    smoke(ap.parse_args().dest)
