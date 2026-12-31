"""Prospective workload sources, input pairing and reproducibility lock."""
from pathlib import Path

import numpy as np

from benchmarks.bert import load_fixture
from benchmarks.phase28.calibrate import runtime, save
from benchmarks.phase28.design import checksum
from slotopt.contextual import digest
from slotopt.dag import source_for
from slotopt.replay import load
from .profiles import ROOT, SPEC, HISTORY

HERE = Path("benchmarks/phase29")
MODEL = Path("artifacts/bert/model.safetensors")


def names():
    return ([f"{m}-{n}" for n in SPEC["features"] for m in SPEC["motifs"]]
            + [f"{k}-{i}" for i in range(2) for k in ("qkv","ffn")])


def generated(motif,n):
    rng = np.random.default_rng(SPEC["seed"]+n+100*SPEC["motifs"].index(motif))
    offsets = np.subtract.outer(np.arange(n),np.arange(n)).T % n
    def weights(k):
        active = rng.choice(n,k,replace=False)
        return rng.choice([-3,-2,-1,1,2,3],(n,n))*np.isin(offsets,active)/64
    w,u,v = weights(n//2+1),weights(n),weights(n//4+2)
    nodes,out = {
        "twins": ([(w,0),(u,0),("add",1,2)],[3,1]),
        "asymmetric": ([(v,0),("square",0),(u,2),("add",1,3),("add",0,4)],[5]),
        "shared": ([(w,0),(v,1),(u,1)],[2,3]),
        "mix": ([(w,0),("square",0),("add",1,2),(v,3)],[4,1])
    }[motif]
    return source_for(n,1,nodes,out)


def case(name):
    """Return a source, optional token inputs and an independent weight reference."""
    motif,index = name.split("-")
    if motif in SPEC["motifs"]:
        return generated(motif,int(index)),None,None
    from safetensors import safe_open
    _,tokens,meta = load_fixture(MODEL)
    if meta["sha256"] != SPEC["weights"]:
        raise ValueError("wrong weights")
    with safe_open(str(MODEL),framework="np") as f:
        def mat(key):
            return f.get_tensor(f"bert.encoder.layer.{index}.{key}.weight").astype(float)
        if motif=="qkv":
            matrices = [mat("attention.self."+k) for k in ("query","key","value")]
            nodes,out = [(a,0) for a in matrices],[1,2,3]
            def direct(x):
                return [a @ x for a in matrices]
        elif motif=="ffn":
            up,down = mat("intermediate.dense"),mat("output.dense")
            nodes,out = [(up,0),("square",1),(down,2),("add",0,3)],[4]
            def direct(x):
                return [x+down @ np.square(up @ x)]
        else:
            raise ValueError("unknown fragment")
    def expected(x):
        return tuple(np.tile(y.ravel(),4) for y in direct(x))
    return source_for(128,1,nodes,out),tokens,expected


def inputs(name,src,tokens):
    rng = np.random.default_rng(SPEC["seed"]+10000+names().index(name))
    for i in range(-1,SPEC["rounds"]):
        if tokens is not None and 0 <= i < tokens.shape[1]:
            yield tokens[:,i:i+1].copy()
        else:
            yield rng.uniform(-.1,.1,(src["features"],1))


def files():
    paths = [*Path("slotopt").glob("*.py"), *Path("slotopt/contextual").glob("*.py"),
             *Path("slotopt/robust").glob("*.py"), *Path("benchmarks/phase28").glob("*.py"),
             Path("benchmarks/phase28/protocol.json"), Path("benchmarks/bert.py"),
             Path("benchmarks/polynomials.py"),Path("benchmarks/chain_calibration.py"),
             Path("benchmarks/dag_calibration.py"), ROOT/"calibration.json",
             *(HERE/k for k in ("protocol.json","design.py","profiles.py","freeze.py","online.py")),
             *(HISTORY/f"{n:02d}/prices.json" for n in range(1,17))]
    return {str(p):checksum(p) for p in sorted(paths)}


def verify():
    record = load(ROOT/"lock.json")
    if files()!=record["files"] or list(record["sources"])!=names():
        raise ValueError("phase 29 lock changed")
    archive = load(ROOT/"calibration.json")
    if runtime() != archive["env"]:
        raise ValueError("unexpected calibration environment")
    return archive,record["sources"]


if __name__=="__main__":
    save(ROOT/"lock.json",dict(files=files(),sources={k:digest(case(k)[0]) for k in names()}))
    print(checksum(ROOT/"lock.json"))
