"""Structural screen on an untrusted candidate. Never dispatches to a CKKS backend."""

from dataclasses import replace

from benchmarks.polynomials import target_maps
from slotopt.demand import slot_demand
from slotopt.ir import Builder, Op, Program
from .design import CONFIG, digest
from .extract import serial


def decode(t):
    ops = []
    for name, a, *b in t["ops"]:
        if name in ("mul", "mask"):
            op = Op(name, (a,), weights=tuple(b[0]))
        elif name == "rotate":
            op = Op(name, (a,), shift=b[0])
        else:
            op = Op(name, (a,*b))
        ops.append(op)
    g = Program(t["width"], tuple(ops), tuple(t["outputs"]))
    if serial(g) != t:
        raise ValueError("noncanonical graph")
    g.schedule()
    return g


def first_diff(want, got):
    for i, (a,b) in enumerate(zip(want, got, strict=True)):
        for j,(left,right) in enumerate(zip(a,b,strict=True)):
            if left != right:
                k = next(k for k in sorted(left.keys() | right.keys()) if left.get(k,0)!=right.get(k,0))
                return [i,j,list(k),str(left.get(k,0)),str(right.get(k,0))]
    return None


def rotate(indices, k, width):
    return frozenset((j-k)%width for j in indices)


def known_zeros(g, packed):
    """Conservative structural zeros. Do not assume cancellation."""
    result = [frozenset(i for i,x in enumerate(packed) if x == "zero")]
    for op in g.ops:
        z = result[op.args[0]]
        if op.kind == "rotate":
            z = rotate(z, op.shift, g.width)
        elif op.kind == "add":
            z = z & result[op.args[1]]
        elif op.kind in ("mask","mul"):
            z = z.union(i for i,w in enumerate(op.weights) if w == 0)
        result.append(z)
    return result


def masks(g):
    return [r for r,op in enumerate(g.ops,1) if op.kind == "mask" and 0 in op.weights]


def erase(g, r, changes=None):
    """Bypass one unary mask, updating every user and returned register."""
    if r not in masks(g):
        raise ValueError("not an explicit mask")
    base = g.ops[r-1].args[0]
    def remap(x):
        return base if x == r else x-int(x>r)
    ops = []
    for i,op in enumerate(g.ops,1):
        if i == r:
            continue
        if changes and i in changes:
            op = replace(op,weights=changes[i])
        ops.append(replace(op,args=tuple(map(remap,op.args))))
    return Program(g.width, tuple(ops), tuple(map(remap,g.outputs)))


def fold(g, r, aligned):
    """Carry a mask forward until each path meets an existing plaintext product.

    F stops at adds. C also uses M*a + M*b = M*(a+b) for identical masks.
    A pending (unabsorbed) mask at any public register blocks the rewrite.
    """
    pending = {r:frozenset(i for i,x in enumerate(g.ops[r-1].weights) if not x)}
    changes = {}
    for i, op in enumerate(g.ops[r:], r+1):
        if not any(a in pending for a in op.args):
            continue
        z = pending.get(op.args[0])
        if op.kind == "add":
            if not aligned or z != pending.get(op.args[1]):
                return None
            pending[i] = z
        elif op.kind == "rotate":
            pending[i] = rotate(z,op.shift,g.width)
        elif op.kind == "square":
            pending[i] = z
        else:
            changes[i] = tuple(0 if j in z else w for j,w in enumerate(op.weights))
    if any(o in pending for o in g.outputs):
        return None
    return erase(g,r,changes)


def optimize(g, packed, mode):
    """Repeat a deterministic first legal rewrite, recomputing after every step."""
    if mode not in ("Z","F","C","A","CA"):
        raise ValueError(mode)
    original = list(range(len(g.ops)+1))
    trace = []
    while True:
        z = known_zeros(g, packed)
        need = slot_demand(g)
        for r in masks(g):
            op = g.ops[r-1]
            holes = {i for i,w in enumerate(op.weights) if not w}
            reason = "zero"
            if holes <= z[op.args[0]]:
                h = erase(g,r)
            elif "A" in mode and not ((holes - z[op.args[0]]) & need[r]):
                reason, h = "demand", erase(g,r)
            elif mode in ("F","C","CA"):
                reason, h = "fold", fold(g,r,mode!="F")
            else:
                h = None
            if h is not None:
                trace.append([original.pop(r),reason])
                g = h
                break
        else:
            return g, trace


def inspect_masks(g, src, origins, want):
    """Try all single deletions, including unsafe ones. Record the first witness."""
    if len(masks(g)) > CONFIG["max_masks_for_oracle"]:
        raise ValueError("exact deletion budget exceeded")
    need, zeros = slot_demand(g), known_zeros(g,src["input"])
    rows = []
    for r in masks(g):
        op = g.ops[r-1]
        holes = {i for i,w in enumerate(op.weights) if w == 0}
        users = [i for i,o in enumerate(g.ops,1) if r in o.args]
        changed = first_diff(want, target_maps(src,serial(erase(g,r))))
        conflict = (holes-zeros[op.args[0]]) & need[r]
        if not conflict and changed:
            raise AssertionError("unsound single deletion")
        rows.append(dict(reg=r,kernels=origins.get(str(r),[]), users=users,
                         public=r in g.outputs, blocked=len(holes),
                         need=sorted(need[r]), already_zero=len(holes & zeros[op.args[0]]),
                         conflict=min(conflict,default=None), difference=changed))
    return rows


def grouped(g, src, want):
    """Hand baseline for aligned contiguous reductions with a common power-of-two size.

    Replace the intermediate layout by one flat, strided reduction tree.
    Only accept an exact match to the frozen physical mapping.
    """
    if len(want)!=1 or any(op.kind in ("square","mul") for op in g.ops):
        return None
    sizes = {len(p) for p in want[0] if p}
    if len(sizes)!=1:
        return None
    size, = sizes
    if size<2 or size & (size-1) or g.width%size:
        return None
    b = Builder(g.width)
    reg = 0
    step = size//2
    while step:
        reg = b.add(reg,b.rotate(reg,step))
        step //= 2
    valid = tuple(int(bool(p)) for p in want[0])
    if not all(valid):
        reg = b.mul(reg,valid,mask=True)
    out = b.finish(reg)
    return out if target_maps(src,serial(out)) == want else None


def vector(counts):
    return (counts["products"]+counts["masks"],counts["rotations"],counts["depth"],
            counts["additions"],counts["squares"],len(counts["offsets"]))


def wins(a, b):
    x,y = vector(a),vector(b)
    return all(i<=j for i,j in zip(x,y)) and any(i<j for i,j in zip(x[:3],y[:3]))


def describe(graph, edits=()):
    return dict(counts=vars(graph.counts()),digest=digest(serial(graph)),edits=list(edits))


def study(fixture):
    src = fixture["src"]
    g = decode(fixture["target"])
    want = target_maps(src, fixture["target"])
    tests = inspect_masks(g,src,fixture["origins"],want)
    plans = {"R":describe(g)}
    for mode in ("Z","F","C","A","CA"):
        candidate, edits = optimize(g,src["input"],mode)
        if first_diff(want, target_maps(src,serial(candidate))):
            raise AssertionError("combined rewrite changed output "+mode)
        plans[mode] = describe(candidate,edits)
    hand = grouped(g,src,want)
    if hand is not None:
        plans["H"] = describe(hand)
    return dict(masks=tests, policies=plans)
