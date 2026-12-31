"""Checked composition and replay. Search is untrusted and imported separately."""
from dataclasses import dataclass
import json

from ..bridge import VerifiedPlan
from ..contextual import digest
from ..shared import Unknown, NoWitness, Limit, natural, require
from ..validation import fields, layout, vector, validate


def snapshot(*docs):
    return json.loads(json.dumps(docs, allow_nan=False, separators=(",",":")))


def source(s,width,lim):
    """Check the original contract, including nodes which composition removes."""
    fields(s,"version","features","batch","input","nodes","outputs")
    n,b = s["features"],s["batch"]
    require(natural(s["version"]) and s["version"]==1 and
            all(natural(x) and x>0 for x in (n,b,width)), "source dimensions")
    require(type(s["nodes"]) is list and s["nodes"] and
            type(s["outputs"]) is list and s["outputs"],"empty source")
    if len(s["nodes"])>128:
        raise Unknown("node limit")
    lim.pay(n+width*(len(s["nodes"])+len(s["outputs"])+1))
    layout(s["input"],0,n,b,width)
    sizes = [n]
    for i,node in enumerate(s["nodes"],1):
        kind = node["op"]
        if kind not in ("add","square","linear"):
            raise Unknown("source operator")
        fields(node,"op","args",*(["weights"] if kind=="linear" else []))
        args = node["args"]
        vector(args,2 if kind=="add" else 1)
        require(all(natural(p) and p<i for p in args),"source edge")
        m = sizes[args[0]]
        require(all(sizes[p]==m for p in args),"operand size mismatch")
        if kind=="linear":
            w = node["weights"]
            require(type(w) is list and w,"empty matrix")
            lim.pay(m*len(w))
            for row in w:
                vector(row,m)
                if any(type(x) is not int or x.bit_length()>53 for x in row):
                    raise Unknown("expected small integer source coefficients")
            m = len(w)
        sizes.append(m)
    for spec in s["outputs"]:
        fields(spec,"node","slots")
        i = spec["node"]
        require(natural(i) and 0<i<len(sizes),"bad source output")
        layout(spec["slots"],i,sizes[i],b,width,public=True)
    return sizes


def collapse(s,lim):
    """Given a checked source, compose its binary linear DAG over integers."""
    if len(s["outputs"])!=1 or s["outputs"][0]["node"]!=len(s["nodes"]):
        raise Unknown("collapse requires a single final result")
    n = s["features"]
    lim.pay(n*n)
    rows = [[[int(i==j) for j in range(n)] for i in range(n)]]
    for node in s["nodes"]:
        args = [rows[i] for i in node["args"]]
        if node["op"]=="square":
            raise Unknown("nonlinear boundary")
        if node["op"]=="add":
            lim.pay(n*len(args[0]))
            out = [[x+y for x,y in zip(a,b,strict=True)] for a,b in zip(*args,strict=True)]
        else:
            a, = args
            w = node["weights"]
            lim.pay(n*len(w)*len(a))
            if any(v not in (0,1) for r in w for v in r):
                raise Unknown("nonbinary source")
            out = []
            for r in w:
                result = [0]*n
                for bit,row in zip(r,a,strict=True):
                    if bit:
                        result = [x+y for x,y in zip(result,row,strict=True)]
                out.append(result)
        if any(v>1 for r in out for v in r):
            raise Unknown("nonbinary composition")
        rows.append(out)
    return dict(s,nodes=[dict(op="linear",args=[0],weights=rows[-1])],
                outputs=[dict(s["outputs"][0],node=1)])


@dataclass(frozen=True)
class Bound:
    original: str
    method: str
    plan: VerifiedPlan
    work: int

    @property
    def ids(self):
        return (self.original,self.method,*self.plan.ids)


def bind(s,t,w,method,lim):
    sub = collapse(s,lim) if method=="collapse" else s
    remaining = lim.work-lim.used
    try:
        plan = VerifiedPlan.from_case((sub,t,w),budget=remaining,expected_source=digest(sub))
    except ValueError as e:
        if str(e).startswith("UNKNOWN"):
            raise Unknown(str(e)) from e
        raise
    lim.pay(plan.work)
    return Bound(digest(s),method,plan,lim.used)


def replay(src,target,receipt,*,expected_source,budget=10_000_000):
    """Reconstruct the authorized source transformation, never trust an exported matrix."""
    s,t,r = snapshot(src,target,receipt)
    fields(r,"method","ids","proof")
    require(digest(s)==expected_source,"original source changed")
    require(r["method"] in ("blocks","collapse"),"unsupported derivation")
    lim = Limit(budget)
    source(s,t["width"],lim)
    bound = bind(s,t,r["proof"],r["method"],lim)
    require(list(bound.ids)==r["ids"],"stale receipt")
    return bound


def eligible(s,t,w,lim):
    verdict = validate(s,t,w,budget=lim.work-lim.used)
    lim.pay(verdict.work)
    if verdict.status=="UNKNOWN":
        raise Unknown(verdict.detail)
    return verdict.status=="ACCEPT"


def recover(src,target,*,expected_source,mode="auto",budget=10_000_000,candidates=512):
    """Return a receipt and an independently usable, bound plan."""
    from .propose import proposals, program
    if mode not in ("auto","collapse","blocks"):
        raise ValueError("unknown mode")
    s,t = snapshot(src,target)
    require(digest(s)==expected_source,"original source changed")
    lim = Limit(budget,candidates)
    source(s,t["width"],lim)
    graph = program(t,lim)
    if mode!="blocks":
        proof = dict(version=3,blocks=[dict(end=len(graph.ops),slots=s["outputs"][0]["slots"],
                                            tags=[],rule="sum")])
        try:
            flat = collapse(s,lim)
        except Unknown:
            if mode=="collapse" or lim.used>lim.work:
                raise
        else:
            if eligible(flat,t,proof,lim):
                bound = bind(s,t,proof,"collapse",lim)
                return dict(method="collapse",ids=list(bound.ids),proof=proof),bound
            if mode=="collapse":
                raise NoWitness("single sum block failed")
    for proof in proposals(s,graph,lim):
        if eligible(s,t,proof,lim):
            bound = bind(s,t,proof,"blocks",lim)
            return dict(method="blocks",ids=list(bound.ids),proof=proof),bound
    raise NoWitness("no verified block proposal")
