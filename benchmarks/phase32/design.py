"""Trusted interfaces independent of Rotom layout utilities."""
from itertools import combinations, permutations
from math import prod
from pathlib import Path

import numpy as np

from slotopt.replay import load

ROOT = Path("results/phase32")
SPEC = load(Path("benchmarks/phase32/protocol.json"))


def designs():
    axes = list(permutations(SPEC["axes"]))
    for k,(a,b) in enumerate(permutations(axes,2)):
        for j,(c,d) in enumerate(combinations([v for v in axes if v!=b],2)):
            yield f"fork-{k:02d}-{j}",(a,b,c,d,False)
            if k==0:
                yield f"shift-{k:02d}-{j}",(a,b,c,d,True)


def coords(order):
    return np.arange(prod(SPEC["shape"])).reshape(SPEC["shape"]).transpose(order).ravel().tolist()


def source(a,b,c,d,shifted):
    # The hidden permutation b never enters the trusted source.
    slots = coords(a)
    n = len(slots)
    identity = np.eye(n,dtype=int).tolist()
    return dict(version=1,features=n,batch=1,input=slots[1:]+slots[:1] if shifted else slots,
                nodes=[dict(op="linear",args=[p],weights=identity) for p in (0,1,1)],
                outputs=[dict(node=2,slots=coords(c)),dict(node=3,slots=coords(d))])
