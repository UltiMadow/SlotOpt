"""Post-hoc width sweep. Test whether the shallowest feasible context always suffices."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

from slotopt.contextual import digest, optimize
from slotopt.dag import source_for
from slotopt.replay import load
from benchmarks.polynomials import difference
from .calibrate import ROOT, SPEC, runtime, save
from .design import checksum, verify

OUT = ROOT/"transfer"
WIDTHS = (16,32,64)
DENSITIES = (0.125,0.5,1.0)
TOPOLOGIES = ("residual","pinned")
BABIES = (2,4,8)


def sources():
    # Keep the squared projection as a second public output, forcing periodic storage.
    # Only the independent sibling changes between residual and pinned.
    for n in WIDTHS:
        rng = np.random.default_rng(28077+n)
        cols = rng.permutation(n)
        matrix = rng.choice([-3,-1,1,3], (n,n))/64
        bands = (np.arange(n)[None,:]-np.arange(n)[:,None]) % n
        for frac in DENSITIES:
            count = int(n*frac)
            w = matrix*np.isin(bands, cols[:count])
            for family in TOPOLOGIES:
                nodes = [(w,0),("square",1),("square",0)]
                if family == "pinned":
                    nodes.extend([("square",3),("square",4)])
                end = len(nodes)
                nodes.append(("add",2,end))
                yield f"{family}-{n}-{count}",source_for(n,1,nodes,[end+1,2])


def profiles():
    original = verify()
    data = load(OUT/"calibration.json")
    if data["env"] != runtime():
        raise ValueError("environment mismatch")
    return [p for p in original if p["slots"] == 64]+data["profiles"]


def plan(src, ps):
    result, artifacts = {}, {}
    sid = digest(src)
    for policy in ("shallow","joint","single"):
        calls = 1 if policy == "single" else 100
        kw = dict(widths=BABIES, calls=calls, shallowest=policy=="shallow")
        best = optimize(src, ps, **kw)
        other = optimize(src, ps, exhaustive=True, **kw)
        if best.score != other.score:
            raise ValueError("different unmerged optimum")
        win, triple = best.materialize(expected_source=sid, budget=SPEC["validation"])
        if difference(*triple[:2]) is not None:
            raise ValueError("different polynomial")
        pid = win.plan.program_id
        if pid in artifacts and artifacts[pid] != triple:
            raise ValueError("witness changed")
        artifacts[pid] = triple
        c = win.plan.graph.counts()
        result[policy] = dict(ids=win.plan.ids, depth=win.cost.depth,
                              predicted_ns=win.cost.online_ns, setup_ns=win.cost.setup_ns,
                              layout=win.path, required=c.depth, rotations=c.rotations,
                              products=c.products, masks=c.masks, offsets=len(c.offsets))
    return dict(source=sid, policies=result, artifacts=artifacts)


def protocol():
    files = [Path(__file__),Path(__file__).with_name("width_timing.py"),
             OUT/"calibration.json",ROOT/"lock.json"]
    return dict(probes={name:digest(s) for name,s in sources()},
                files={p.name:checksum(p) for p in files}, rounds=SPEC["rounds"],
                repeats=2, input_seed=28091, order_seed=28111, bootstrap=SPEC["bootstrap"])


def freeze(dest):
    ps = profiles()
    results = {name:plan(src,ps) for name,src in sources()}
    save(dest, dict(protocol=protocol(), cases=results))
    print(Counter((v["policies"]["shallow"]["depth"],v["policies"]["joint"]["depth"])
                  for v in results.values()))
    if dest == OUT/"selection.json":
        with (OUT/"selected.sha256").open("x") as f:
            f.write(checksum(dest)+"\n")


def frozen():
    profiles()
    path = OUT/"selection.json"
    if checksum(path) != (OUT/"selected.sha256").read_text().strip():
        raise ValueError("width selection changed")
    record = load(path)
    if record["protocol"] != protocol():
        raise ValueError("width protocol changed")
    return record["cases"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze",type=Path)
    args = ap.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        import json
        env = runtime()
        items = []
        for n in WIDTHS[1:]:
            for d in SPEC["depths"]:
                out = subprocess.check_output([sys.executable,"-m","benchmarks.phase28.calibrate",
                    str(OUT/"calibration.json"),"--worker", str(n*4),str(d)],timeout=SPEC["timeout_s"])
                items.append(json.loads(out))
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/"calibration.json", dict(env=env, profiles=items))
