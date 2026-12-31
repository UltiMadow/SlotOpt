"""Typed Lean input for small trusted fixtures. No accepted status is exported to Lean."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.phase34.heir import check
from benchmarks.phase35 import cases
from benchmarks.phase35.study import edits
from benchmarks.polynomials import difference
from slotopt.contextual import digest
from slotopt.regions import collapse, replay, Limit
from slotopt.replay import load
from slotopt.shared import recover as shared


def source(s):
    n,b = s["features"],s["batch"]
    ops = []
    sizes = [n*b]
    for node in s["nodes"]:
        kind = node["op"]
        a,*other = node["args"]
        w = sizes[a]
        if kind=="linear":
            matrix = node["weights"]
            w = len(matrix)*b
            op = dict(lin=dict(a=a,batch=b,matrix=matrix))
        elif kind=="square":
            op = dict(square=dict(a=a,width=w))
        elif kind=="add":
            op = dict(add=dict(a=a,b=other[0],width=w))
        else:
            raise ValueError(kind)
        ops.append(op)
        sizes.append(w)
    outs = [[o["node"],[None if k=="zero" else k for k in o["slots"]]] for o in s["outputs"]]
    return dict(inputs=list(range(n*b)),ops=ops,outputs=outs)


def target(s,t):
    w = t["width"]
    n = s["features"]*s["batch"]
    packed = [None if v=="zero" else n+i if v=="any" else v for i,v in enumerate(s["input"])]
    ops = []
    for kind,a,*tail in t["ops"]:
        if kind=="rotate":
            op = dict(rot=dict(a=a,k=tail[0],width=w))
        elif kind=="add":
            op = dict(add=dict(a=a,b=tail[0],width=w))
        elif kind=="square":
            op = dict(square=dict(a=a,width=w))
        elif kind in ("mul","mask"):
            op = dict(pt=dict(a=a,weights=tail[0]))
        else:
            raise ValueError(kind)
        ops.append(op)
    return dict(inputs=packed,ops=ops,outputs=[[r,list(range(w))] for r in t["outputs"]])


def controls():
    x = dict(inputs=[0,None],ops=[],outputs=[[0,[0,1]]])
    y = dict(x,inputs=[0,1])
    yield "free","padding",x,y,"unequalForms"
    yield "shape","out-of-range",x,dict(x,outputs=[[0,[0,2]]]),"invalid"
    yield "order","outputs",dict(x,outputs=[[0,[0]],[0,[1]]]),dict(x,outputs=[[0,[1]],[0,[0]]]),"unequalForms"
    yield "budget","zero",x,dict(x,ops=[dict(rot=dict(a=0,k=1,width=2))]),"unknown"
    case = load(Path("results/phase33/held/flat.json"))["join-16-2/interleaved"]
    s,t = case["src"],case["target"]
    q = shared(s,t,expected_source=digest(s)).case[1]
    yield "transport","original",source(s),target(s,t),"accept"
    yield "transport","reordered",target(s,t),target(s,q),"accept"
    # Manual projection of this specific HEIR server body on a logical period
    # of 16. The final decode loop selects slots 0..3. Not an MLIR importer.
    check(Path("results/phase34/heir/join-16.mlir").read_text())
    mat = [[int(j%4==i)+int(j//4==i) for j in range(16)] for i in range(4)]
    spec = dict(inputs=list(range(16)),ops=[dict(lin=dict(a=0,batch=1,matrix=mat))],
                outputs=[[1,[0,1,2,3]]])
    server = target(dict(features=16,batch=1,input=list(range(16))),
                    dict(width=16,ops=[["rotate",0,1],["add",0,1],["rotate",2,2],
                                       ["add",2,3],["add",4,4]],outputs=[5]))
    server["outputs"] = [[5,[0,1,2,3]]]
    yield "heir","mixed-axes",spec,server,"unequalForms"


def factored():
    """The earlier shared 2z example, returning y and u in that order."""
    def lin(parent,matrix):
        return dict(op="linear",args=[parent],weights=matrix)
    s = dict(version=1,features=2,batch=1,input=[0,1],
             nodes=[lin(0,[[1,1],[1,-1]]),lin(1,[[4,0],[0,6]]),lin(1,[[10,0],[0,14]])],
             outputs=[dict(node=i,slots=[0,1]) for i in (2,3)])
    t = dict(version=1,width=2,outputs=[5,6],
             ops=[["rotate",0,1],["mul",0,[2,-2]],["mul",1,[2,2]],
                  ["add",2,3],["mul",4,[2,3]],["mul",4,[5,7]]])
    return s,t


def additional():
    s,t = factored()
    for name,coef in (("scaled",7),("wrong",6)):
        t["ops"][-1][2][1] = coef
        status = "unequalForms" if difference(s,t) else "accept"
        yield "factor",name,source(s),target(s,t),status
    x = dict(inputs=[None],ops=[],outputs=[[0,[0]]])
    y = dict(inputs=[0],ops=[dict(pt=dict(a=0,weights=[-1])),dict(add=dict(a=0,b=1,width=1))],
             outputs=[[2,[0]]])
    yield "cancel","opposites",x,y,"accept"


def corpus():
    records = load(Path("results/phase35/receipts.json"))
    for _,key,case,_ in cases():
        if not case:
            continue
        s,t,_ = case
        receipt = records[key]
        bound = replay(s,t,receipt,expected_source=digest(s))
        lhs,rhs = source(s),target(s,t)
        yield "direct",key,lhs,rhs,"accept"
        if bound.method=="collapse":
            flat = collapse(s,Limit(10_000_000))
            if digest(flat)!=bound.plan.source_id:
                raise ValueError("stale composed source")
            yield "composition",key,lhs,source(flat),"accept"
            yield "derived",key,source(flat),rhs,"accept"
        for label,reg,changed in edits(t):
            verdict = "unequalForms" if difference(s,changed) else "accept"
            yield "edit",f"{key}/{label}/{reg}",lhs,target(s,changed),verdict
    yield from controls()
    yield from additional()


def export(dest):
    dest.mkdir()
    with (dest/"input.jsonl").open("x") as jobs, (dest/"reference.csv").open("x") as rows:
        rows.write("key,expected,sha256\n")
        for group,name,s,t,status in corpus():
            key = group+"/"+name
            job = dict(key=key,src=s,dst=t,limit=0 if group=="budget" else 1024)
            data = json.dumps(job,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n"
            jobs.write(data)
            rows.write(f"{key},{status},{sha256(data.encode()).hexdigest()}\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("directory",type=Path)
    export(ap.parse_args().directory)
