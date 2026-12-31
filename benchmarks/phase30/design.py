"""Deterministic graphs, price provenance and exact normalization controls."""
from pathlib import Path

import numpy as np

from benchmarks.phase28.design import checksum
from benchmarks.polynomials import target_maps
from slotopt.contextual import compatible, digest
from slotopt.dag import DAG, source_for
from slotopt.replay import load

HERE = Path("benchmarks/phase30")
ROOT = Path("results/phase30")
SPEC = load(HERE/"protocol.json")


def corpus():
    out = {}
    for n in SPEC["features"]:
        for support in SPEC["support"]:
            rng = np.random.default_rng(SPEC["seed"]+n)
            delta = np.subtract.outer(np.arange(n),np.arange(n)).T % n
            def matrix():
                a = rng.choice([-2,-1,1,2],(n,n))
                active = rng.choice(n,n//4+1,replace=False)
                return a if support=="dense" else a*np.isin(delta,active)
            w,v = matrix(),matrix()
            for motif in SPEC["consumers"]:
                nodes = [("square",0),(w,1)]
                if motif=="twins":
                    nodes.append((v,1))
                if motif=="skip":
                    nodes.append(("add",2,1))
                outputs = {"one":[2],"twins":[2,3],"skip":[3]}[motif]
                for pin in SPEC["pin"]:
                    key = f"{motif}-{support}-{n}-{int(pin)}"
                    out[key] = source_for(n,1,nodes,outputs+([1] if pin else []))
    return out


def prices(src):
    w = len(src["input"])
    a,b = SPEC["profiles"]
    ps = load(a)["profiles"] if w<=64 else load(b)
    result = [p for p in compatible(ps,w) if p["depth"] in SPEC["depths"]]
    if [p["depth"] for p in result]!=SPEC["depths"]:
        raise ValueError("incomplete depth calibration")
    return result


def family(src):
    return DAG(src,prices(src)[-1],widths=SPEC["widths"],limit=SPEC["limit"])


def lock():
    files = [Path(k) for k in SPEC["profiles"]]
    files.extend([HERE/"protocol.json",HERE/"design.py",HERE/"study.py",HERE/"online.py",
                  Path("slotopt/absorption/__init__.py"),Path("slotopt/contextual/__init__.py"),
                  Path("benchmarks/polynomials.py"),*Path("slotopt").glob("*.py")])
    return dict(files={str(f):checksum(f) for f in sorted(files)},
                sources={k:digest(v) for k,v in corpus().items()})


def normalized(case,node):
    """Open h as independent inputs, obtain all physical rows modulo its period."""
    src,t,p = case
    parent, = src["nodes"][node-1]["args"]
    start = p["blocks"][parent-1]["end"]
    end = p["blocks"][node-1]["end"]
    # Only feed the ancestry of this result, stopping at the square's output.
    todo,live = [end],{start}
    while todo:
        v = todo.pop()
        if v in live:
            continue
        if v<start:
            raise ValueError("crossing the producer boundary")
        live.add(v)
        ins = t["ops"][v-1]
        todo.extend(ins[1:3] if ins[0]=="add" else ins[1:2])
    renumber = {r:i for i,r in enumerate(sorted(live))}
    ops = []
    for v in sorted(live-{start}):
        ins = list(t["ops"][v-1])
        ins[1] = renumber[ins[1]]
        if ins[0]=="add":
            ins[2] = renumber[ins[2]]
        ops.append(ins)
    rows, = target_maps(src,dict(ops=ops,outputs=[len(ops)]))
    n = src["features"]
    return [{(j-i)%n:a for (j,),a in row.items()} for i,row in enumerate(rows)]


def direct_offsets(w):
    n = len(w)
    return [{(j-i)%n:a for j,a in enumerate(row) if a} for i,row in enumerate(w)]*4
