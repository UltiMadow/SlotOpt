"""Call pinned Rotom lowering, translate both readers together and test every basis."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from benchmarks.phase23.collect import check_rotom
from benchmarks.phase23.design import ROOT, WHEEL
from benchmarks.phase28.calibrate import save
from benchmarks.rotom_relayout import exercise, samples, Unsupported, REVISION
from slotopt.contextual import digest
from slotopt.replay import load
from .design import SPEC, coords, designs, source


def translate(pack,middle,roots,n):
    from ir.he import HEOp
    ids = {id(pack):0}
    ops = []
    def visit(r):
        if id(r) in ids:
            return ids[id(r)]
        if r.op==HEOp.ADD:
            op = ["add",visit(r.cs[0]),visit(r.cs[1])]
        elif r.op==HEOp.ROT:
            k = int(r.cs[1])%n
            if k==0:
                return visit(r.cs[0])
            op = ["rotate",visit(r.cs[0]),k]
        elif r.op==HEOp.MUL and r.cs[1].op==HEOp.MASK:
            mask, = r.cs[1].cs
            if len(mask)!=n or any(x not in (0,1) for x in mask):
                raise ValueError("unexpected mask")
            op = ["mask",visit(r.cs[0]),list(map(int,mask))]
        else:
            raise ValueError(f"unsupported node {r.op}")
        ops.append(op)
        ids[id(r)] = len(ops)
        return len(ops)
    ends = [visit(root) for root in roots]
    return dict(version=1,width=n,ops=ops,outputs=ends),ids[id(middle)]


def build(a,b,c,d,shifted):
    from backends.toy import Toy, _toy_post_order
    from frontends.tensor import TensorTerm
    from ir.he import HETerm
    from ir.layout import Layout
    from lower.lower_conversion import lower_relayout
    shape,n = SPEC["shape"],SPEC["basis"]
    term = TensorTerm.Tensor("x",shape,True)
    def layout(order):
        s = "".join(f"[{i}:{shape[i]}:1]" for i in order)
        v = Layout.from_string(s,n,True)
        v.term = term
        if v.num_ct()!=1:
            raise ValueError("expected one ciphertext")
        return v
    first,inner = layout(a),layout(b)
    pack = HETerm.pack(first,"0 rot:1" if shifted else "0")
    x = pack << -1 if shifted else pack
    middle = lower_relayout({0:x},first,inner)[0]
    roots = [lower_relayout({0:middle},inner,layout(o))[0] for o in (c,d)]
    tape,cut = translate(pack,middle,roots,n)
    src = source(a,b,c,d,shifted)
    seen = set()
    order = [v for root in roots for v in _toy_post_order(root,seen)]
    for basis in np.eye(n):
        dense = basis.reshape(shape)
        toy = Toy({},{"x":dense},SimpleNamespace(n=n))
        for v in order:
            toy.env[v] = toy.eval(v)
        np.testing.assert_array_equal(toy.env[pack],basis[src["input"]])
        np.testing.assert_array_equal(toy.env[middle],dense.transpose(b).ravel())
        for root,axes in zip(roots,(c,d),strict=True):
            np.testing.assert_array_equal(toy.env[root],dense.transpose(axes).ravel())
    return dict(source=digest(src),target=tape),dict(end=cut,slots=coords(b))


def capture(dest):
    check_rotom()
    sys.path[:0] = [str(ROOT.resolve()),str(WHEEL.resolve())]
    prev = load("results/phase26/rotom.json")
    if REVISION!=SPEC["revision"] or prev["rotom"]!=REVISION:
        raise ValueError("wrong revision")
    controls = []
    for old,params in zip(prev["conversion"],samples(),strict=True):
        try:
            triple,bound = exercise(*params)
        except Unsupported as exc:
            if old["reason"]!=str(exc):
                raise
            controls.append(dict(name=old["name"],reason=str(exc)))
        else:
            if list(triple)!=old["case"]:
                raise ValueError("old tape drift")
            controls.append(dict(name=old["name"],program=bound.program_id))
    flat,hidden = {},{}
    for name,args in designs():
        flat[name],hidden[name] = build(*args)
    if len(flat)!=SPEC["cases"]:
        raise ValueError("incomplete capture")
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"flat.json",flat)
    save(dest/"oracle.json",hidden)
    save(dest/"controls.json",dict(revision=REVISION,controls=controls))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    with redirect_stdout(io.StringIO()):
        capture(args.dest)
    print(SPEC["cases"],"forks with all basis checks")
