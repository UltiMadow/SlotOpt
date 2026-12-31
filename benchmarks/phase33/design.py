"""Declared logical graphs, paired schedules, and schedule-blind overlap checks."""
from itertools import permutations
from pathlib import Path
import random

import numpy as np

from slotopt.contextual import digest
from slotopt.replay import load

HERE = Path("benchmarks/phase33")
ROOT = Path("results/phase33")
SPEC = load(HERE/"protocol.json")
# A scalar specifies an identity edge. Tuples are aligned joins.
GRAPHS = {
    "two": ([0,1,1],[2,3]),
    "three": ([0,1,1,1],[2,3,4]),
    "pad2": ([0,1,1],[2,3]),
    "pad3": ([0,1,1,1],[2,3,4]),
    "tree": ([0,1,2,2,1,5,5],[3,4,6,7]),
    "join": ([0,1,2,2,1,1,(3,5)],[7,4,6]),
    "cascade": ([0,1,2,2,1,(3,5),6,6],[4,7,8]),
    "fan": ([0,1,1,1,1],[2,3,4,5]),
    "nested": ([0,1,1,2,2,3,3,3],[4,5,6,7,8]),
    "serial": ([0,1,2,1,1,1],[3,4,5,6])
}


def designs(split):
    cfg = SPEC[split]
    for kind in ("rotom","packed"):
        for family in cfg[kind]:
            for w in cfg["widths"]:
                for i in range(cfg["replicas"]):
                    name = f"{family}-{w}-{i}"
                    yield name,kind,family,w,i


def logical(family,batch,features,layouts):
    links,leaves = GRAPHS[family]
    ident = np.eye(features,dtype=int).tolist()
    nodes = [dict(op="linear",args=[p],weights=ident) if type(p) is int
             else dict(op="add",args=list(p)) for p in links]
    return dict(version=1,features=features,batch=batch,input=layouts[0],nodes=nodes,
                outputs=[dict(node=i,slots=layouts[i]) for i in leaves])


def axes(family,w,i):
    dim = w.bit_length()-1
    orders = list(permutations(range(dim)))
    rng = random.Random(SPEC["seed"]+w*100+1000*list(GRAPHS).index(family)+i)
    rng.shuffle(orders)
    result = [orders.pop()]
    for j,p in enumerate(GRAPHS[family][0],1):
        if type(p) is tuple:
            result.append(result[p[0]])
        elif j==5 and family in ("join","cascade"):
            result.append(result[3])
        else:
            result.append(orders.pop())
    return result


def dependencies(op):
    return op[1:3] if op[0]=="add" else op[1:2]


def share_rotations(target,ends):
    """Optional harness CSE on identical source-register/shift pairs only."""
    ids,cache,ops = {0:0},{},[]
    for i,(op,a,b) in enumerate(target["ops"],1):
        key = (ids[a],b) if op=="rotate" else None
        if key in cache:
            ids[i] = cache[key]
            continue
        ops.append([op,ids[a],ids[b] if op=="add" else b])
        ids[i] = len(ops)
        if key is not None:
            cache[key] = ids[i]
    return (target | dict(ops=ops,outputs=[ids[v] for v in target["outputs"]]),
            [ids[v] for v in ends])


def interleave(t,ends):
    """Sort by earliest issue round and reverse independent ready instructions."""
    levels = [0]
    for op in t["ops"]:
        levels.append(1+max(levels[p] for p in dependencies(op)))
    order = sorted(range(1,len(levels)),key=lambda r:(levels[r],-r))
    ids = {old:new for new,old in enumerate([0]+order)}
    ops = []
    for v in order:
        kind,a,b = t["ops"][v-1]
        ops.append([kind,ids[a],ids[b] if kind=="add" else b])
    return (dict(version=1,width=t["width"],ops=ops,outputs=[ids[r] for r in t["outputs"]]),
            [ids[r] for r in ends])


def signatures(src,t):
    """Hash unfolded dependency expressions. Add order and register IDs are ignored."""
    values = [digest(["input",t["width"]])]
    for op,a,b in t["ops"]:
        key = (sorted((values[a],values[b])) if op=="add" else [values[a],b])
        values.append(digest([op,key]))
    return dict(topology=digest([[(x["op"],x["args"]) for x in src["nodes"]],
                                 [v["node"] for v in src["outputs"]]]),
                interface=digest([src["features"],src["batch"],src["input"],
                                  [v["slots"] for v in src["outputs"]]]),
                source=digest(src),expression=digest([values[r] for r in t["outputs"]]))


def packed(family,w,i):
    links,leaves = GRAPHS[family]
    rng = random.Random(SPEC["seed"]+w*100+1000*list(GRAPHS).index(family)+i)
    size = w//2
    layouts = []
    for j in range(len(links)+1):
        extra = list(range(size))
        rng.shuffle(extra)
        if j==0:
            row = list(range(size))+extra
        elif j in leaves:
            row = list(range(size))+extra[:size//2]+["zero"]*(size//2)
        else:
            row = list(range(size))+extra[:size//2]+["zero"]*(size//4)+["any"]*(size//4)
        rng.shuffle(row)
        layouts.append(row)
    src = logical(family,2,size//2,layouts)
    ops,ends = [],[0]
    def emit(*ins):
        ops.append(list(ins))
        return len(ops)
    for j,p in enumerate(links,1):
        groups = {}
        live = [k for k,v in enumerate(layouts[p]) if type(v) is int]
        for dst,v in enumerate(layouts[j]):
            if v=="zero":
                continue
            # A free slot contains an actual sum of two sources. It must
            # not be used by downstream readers as a copy of either one.
            if v=="any":
                srcs = rng.sample(live,2)
            else:
                choices = [k for k in live if layouts[p][k]==v]
                srcs = [choices[(j+dst)%len(choices)]]
            for k in srcs:
                groups.setdefault((k-dst)%w,[0]*w)[dst] = 1
        end = None
        for k,mask in sorted(groups.items()):
            wire = emit("rotate",ends[p],k) if k else ends[p]
            v = emit("mask",wire,mask)
            end = v if end is None else emit("add",end,v)
        ends.append(end)
    target = dict(version=1,width=w,ops=ops,outputs=[ends[j] for j in leaves])
    return src,target,ends[1:],layouts[1:]
