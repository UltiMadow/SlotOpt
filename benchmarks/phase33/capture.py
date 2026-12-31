"""Generate development or sealed family-held tapes using the pinned Rotom kernels."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from benchmarks.phase23.collect import check_rotom
from benchmarks.phase23.design import ROOT as ROTOM, WHEEL
from benchmarks.phase28.calibrate import save
from .design import GRAPHS, SPEC, axes, designs, interleave, logical, packed, signatures, share_rotations


def external(family,w,i):
    from backends.toy import Toy, _toy_post_order
    from frontends.tensor import TensorTerm
    from ir.he import HEOp, HETerm
    from ir.layout import Layout
    from lower.lower_conversion import lower_relayout
    shape = [2]*(w.bit_length()-1)
    orders = axes(family,w,i)
    term = TensorTerm.Tensor("x",shape,True)
    def layout(order):
        v = Layout.from_string("".join(f"[{d}:2:1]" for d in order),w,True)
        v.term = term
        if v.num_ct()!=1:
            raise ValueError("not a single ciphertext")
        return v
    forms = [layout(o) for o in orders]
    slots = [np.arange(w).reshape(shape).transpose(o).ravel().tolist() for o in orders]
    src = logical(family,1,w,slots)
    pack = HETerm.pack(forms[0],"0")
    roots = [pack]
    links,leaves = GRAPHS[family]
    for j,p in enumerate(links,1):
        if type(p) is int:
            v = lower_relayout({0:roots[p]},forms[p],forms[j])[0]
        else:
            if orders[p[0]]!=orders[p[1]]:
                raise ValueError("unaligned fork")
            v = roots[p[0]]+roots[p[1]]
        roots.append(v)
    ops,ids = [],{id(pack):0}
    def visit(v):
        if id(v) in ids:
            return ids[id(v)]
        if v.op==HEOp.ADD:
            ins = ["add",visit(v.cs[0]),visit(v.cs[1])]
        elif v.op==HEOp.ROT:
            k = int(v.cs[1])%w
            if not k:
                return visit(v.cs[0])
            ins = ["rotate",visit(v.cs[0]),k]
        elif v.op==HEOp.MUL and v.cs[1].op==HEOp.MASK:
            mask, = v.cs[1].cs
            if len(mask)!=w or any(x not in (0,1) for x in mask):
                raise ValueError("bad mask")
            ins = ["mask",visit(v.cs[0]),list(map(int,mask))]
        else:
            raise ValueError("unsupported Rotom operation")
        ops.append(ins)
        ids[id(v)] = len(ops)
        return len(ops)
    ends = [visit(v) for v in roots[1:]]
    target = dict(version=1,width=w,ops=ops,outputs=[ends[j-1] for j in leaves])
    seen = set()
    sequence = [v for root in roots[1:] for v in _toy_post_order(root,seen)]
    for basis in np.eye(w):
        dense = basis.reshape(shape)
        toy = Toy({},{"x":dense},SimpleNamespace(n=w))
        for v in sequence:
            toy.env[v] = toy.eval(v)
        values = [dense]
        for j,p in enumerate(links,1):
            val = values[p] if type(p) is int else values[p[0]]+values[p[1]]
            np.testing.assert_array_equal(toy.env[roots[j]],val.transpose(orders[j]).ravel())
            values.append(val)
    return src,target,ends,slots[1:]


def capture(split,folder):
    check_rotom()
    if ROTOM.name!="Rotom-"+SPEC["rotom"]:
        raise ValueError("unexpected upstream revision")
    sys.path[:0] = [str(ROTOM.resolve()),str(WHEEL.resolve())]
    flat,hidden = {},{}
    for name,kind,family,w,i in designs(split):
        try:
            src,t,ends,layouts = (external if kind=="rotom" else packed)(family,w,i)
            merged = 0
            if i>=2:
                old = t
                t,ends = share_rotations(old,ends)
                merged = len(old["ops"])-len(t["ops"])
                if signatures(src,t)!=signatures(src,old):
                    raise ValueError("CSE changed computation")
            other,cuts = interleave(t,ends)
            if signatures(src,t)!=signatures(src,other):
                raise ValueError("scheduling changed computation")
            for order,target,points in (("original",t,ends),("interleaved",other,cuts)):
                key = name+"/"+order
                flat[key] = dict(src=src,target=target)
                hidden[key] = dict(cuts=points,layouts=layouts)
                if split=="held":
                    hidden[key]["merged"] = merged
        except Exception as exc:
            for order in SPEC["schedules"]:
                flat[name+"/"+order] = dict(failure=f"{type(exc).__name__} {exc}")
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"flat.json",flat)
    save(folder/"reference.json",hidden)
    return len(flat),len(hidden)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split",choices=["dev","held"])
    ap.add_argument("folder",type=Path)
    args = ap.parse_args()
    if args.split=="held":
        from .freeze import verify
        verify()
    with redirect_stdout(io.StringIO()):
        counts = capture(args.split,args.folder)
    print(args.split,"planned, captured",counts)
