"""Capture both sides of Rotom's cleanup. Never pool variants as new sources."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys

import numpy as np

from benchmarks.phase23.collect import check_rotom
from benchmarks.phase23.design import CONFIG, ROOT, WHEEL, canonical, digest, samples
from benchmarks.phase23.extract import ids, inventory, serial, translate, Unsupported
from benchmarks.phase23.sources import build
from benchmarks.phase26.cases import inventory as old_cases, selected
from benchmarks.polynomials import difference, source_maps, target_maps


def frame():
    choices = selected()
    for row in samples():
        if row["split"] == "dev" and (row["group"] != "grid" or row["id"].endswith("-16-4-2")):
            yield row, choices[row["id"]]["form"]
    for name in ("chain", "join", "residual", "fork"):
        yield dict(group="weighted", id="weighted-"+name, template=name), "original"


def weighted(name):
    from frontends.tensor import TensorTerm

    rng = np.random.default_rng(3401)
    inputs = {k: rng.integers(-3,4,(4,4)).astype(float) for k in ("x","a","b")}
    x,a,b = [TensorTerm.Tensor(k,[4,4],k=="x") for k in inputs]
    nodes = []

    def project(parent,key):
        w = inputs[key].astype(int)
        matrix = [[int(i//4 == j//4)*int(w[j%4,i%4]) for j in range(16)] for i in range(16)]
        nodes.append(dict(op="linear", args=[parent], weights=matrix))
        return len(nodes)

    def join(l,r):
        nodes.append(dict(op="add", args=[l,r]))

    h = x @ a
    p = project(0,"a")
    if name == "chain":
        result = h @ b
        project(p,"b")
    elif name == "join":
        result = h + (x @ b)
        join(p,project(0,"b"))
    elif name == "residual":
        result = h + x
        join(p,0)
    elif name == "fork":
        result = (h @ a) + (h @ b)
        join(project(p,"a"),project(p,"b"))
    else:
        raise ValueError(name)
    return result, inputs, 64, dict(version=1,features=16,batch=1,nodes=nodes,
                                     outputs=[dict(node=len(nodes))])


def boundaries(src,t):
    """Co-residence is a necessary test only for fully materialized logical values."""
    regs = target_maps(src,dict(t,outputs=list(range(len(t["ops"])+1))))
    def key(p):
        return tuple(sorted(p.items()))
    sets = [set(map(key,row)) for row in regs]
    union = set.union(*sets)
    internal = []
    sizes = [src["features"]]
    for i,node in enumerate(src["nodes"][:-1],1):
        n = len(node["weights"]) if node["op"]=="linear" else sizes[node["args"][0]]
        sizes.append(n)
        spec = dict(src, nodes=src["nodes"][:i],outputs=[dict(node=i,slots=list(range(n*src["batch"])))])
        row, = source_maps(spec)
        want = {key(x) for x in row if x}
        internal.append(dict(node=i,unique=len(want),missing=len(want-union),
                             registers=[k for k,s in enumerate(sets) if want<=s]))
    return internal


def capture(row,form,roll,src,rec):
    from assignment.assignment import LayoutAssignment
    from backends.toy import Toy
    from lower.lower import Lower
    from tests.test_util import get_default_args
    from util.layout_util import apply_layout
    from ir.dim import DimType

    np.random.seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    if row["group"]=="weighted":
        term,inputs,width,src = weighted(row["template"])
    else:
        term,inputs,width,_ = build(row,form)
    args = get_default_args()
    args.n,args.rolls,args.backend,args.skip_toy_eval_checks = width,roll,"toy",True
    kernel = LayoutAssignment(term,args).run()
    lower = Lower(kernel)
    lower.lower()
    rec["layout"] = kernel.layout.layout_str()
    rec["kernels"] = [[k.op.name,k.layout.layout_str(),len(v)] for k,v in lower.env.items()]
    multi = any(len(v)>1 and k.layout.secret for k,v in lower.env.items())
    for stage in ("before","after"):
        if stage=="after":
            lower.opt()
        item = rec[stage] = {}
        if len(lower.env[kernel])!=1:
            item["reason"]="multiple output ciphertexts"
            continue
        root = lower.env[kernel][0]
        item["counts"] = inventory(root)
        if multi or width>256 or src is None:
            item["reason"] = ("multiple secret ciphertexts" if multi else
                              "width limit" if width>256 else "outside standard adapter")
            continue
        try:
            toy = Toy(lower.env,inputs,args)
            graph,packed,_ = translate(root,lower.env,toy,args,inputs)
            dense = np.asarray(term.eval(inputs))
            dims = kernel.layout.get_dims()
            if dense.size==1 and dims and all(d.dim_type==DimType.EMPTY for d in dims):
                out = [0]+["zero"]*(width-1)
            else:
                out = ids(apply_layout(np.arange(1,dense.size+1).reshape(dense.shape),kernel.layout),
                          dense.size)
            np.testing.assert_array_equal([0 if i=="zero" else dense.ravel()[i] for i in out],
                                          np.asarray(toy.env[root]).ravel())
            s = dict(src,input=packed,outputs=[dict(src["outputs"][0],slots=out)])
            t = serial(graph)
            item.update(src=s,target=t,interface=digest([packed,out]),program=digest(t))
            diff = difference(s,t)
            if diff:
                item["mismatch"] = str(diff)
            else:
                item["internal"] = boundaries(s,t)
        except Unsupported as exc:
            item["reason"] = str(exc)


def generate():
    check_rotom()
    db = {key:c[0] for _,key,c,_ in old_cases(json.loads(Path("results/phase26/rotom.json").read_text()))
          if c and len(c)==3}
    sys.path[:0] = [str(ROOT.resolve()), str(WHEEL.resolve())]
    for row,form in frame():
        for roll in (False,True):
            rec = dict(name=row["id"],group=row["group"],form=form,roll=roll)
            try:
                capture(row,form,roll,db.get(row["id"]),rec)
            except Exception as e:
                rec["error"] = type(e).__name__+": "+str(e)[:160]
            yield rec


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file",type=Path)
    with ap.parse_args().file.open("x") as f, redirect_stdout(io.StringIO()):
        for rec in generate():
            print(canonical(rec), file=f,flush=True)
