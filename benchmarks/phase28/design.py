"""Freeze the graph corpus, cost model and comparisons before executing workloads."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from slotopt.contextual import digest
from slotopt.dag import source_for
from slotopt.replay import load
from .calibrate import ROOT, SPEC, runtime, save

HERE = Path("benchmarks/phase28")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def source(family, batch):
    n = SPEC["features"]
    i = SPEC["families"].index(family)
    rng = np.random.default_rng(SPEC["seed"]+100*i+batch)

    def weights(m, d, k):
        # Dyadic coefficients, distinct active cyclic diagonals per matrix.
        active = rng.choice(n, k, replace=False)
        bands = np.subtract.outer(np.arange(d), np.arange(m)).T % n
        return rng.choice([-3,-2,-1,1,2,3], (m,d))*np.isin(bands, active)/32

    w, u, v = weights(n,n,5), weights(n,n,8), weights(n,n,4)
    nodes, outputs = {
        "fork": ([(w,0),(u,1),(v,1)], [2,3]),
        "residual": ([(w,0),("square",1),(v,2),("add",0,3)], [4]),
        "pin": ([(w,0),(v,1),("square",1),(u,3),("add",2,4)], [5]),
        "dual": ([(w,0),("square",1),(u,2),("add",1,3)], [3,4]),
        "wide": ([(weights(3*n,n,6),0),("square",1),(weights(n,3*n,7),2),("add",3,0)], [4]),
        "bypass": ([(v,0),("square",0),(u,2),("add",1,3),("add",0,4)], [5])
    }[family]
    return source_for(n, batch, nodes, outputs)


def cases():
    return {f"{family}-b{b}":source(family,b)
            for family in SPEC["families"] for b in SPEC["batches"]}


def lock():
    paths = [*Path("slotopt").glob("*.py"), *Path("slotopt/contextual").glob("*.py"),
             HERE/"protocol.json", HERE/"design.py", HERE/"calibrate.py", HERE/"freeze.py",
             HERE/"online.py", HERE/"report.py", Path("benchmarks/polynomials.py"),
             Path("benchmarks/chain_calibration.py"), Path("benchmarks/dag_calibration.py"),
             ROOT/"calibration.json", Path("results/phase27/first/selection.json")]
    return dict(protocol=SPEC, files={str(p):checksum(p) for p in sorted(paths)},
                sources={k:digest(src) for k,src in cases().items()})


def verify():
    if lock() != load(ROOT/"lock.json"):
        raise ValueError("phase 28 lock mismatch")
    r = runtime()
    archive = load(ROOT/"calibration.json")
    if r != archive["env"]:
        raise ValueError("calibration environment mismatch")
    return archive["profiles"]


if __name__ == "__main__":
    save(ROOT/"lock.json", lock())
    print(checksum(ROOT/"lock.json"))
