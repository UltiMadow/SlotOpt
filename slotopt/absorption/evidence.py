"""Forward origin replay for verified single-parent v2 linear blocks.

Receipts summarize evidence for inspection. They never bypass translation
validation or confer execution authority. Work limits apply per snapshot.
"""
from dataclasses import dataclass
import json

from ..bridge import VerifiedPlan
from ..contextual import digest


@dataclass
class Meter:
    remaining: int

    def pay(self,n):
        if n>self.remaining:
            raise ValueError("UNKNOWN: origin trace budget exceeded")
        self.remaining -= n


def snapshot(case,expected_source,budget):
    if type(expected_source) is not str or not expected_source:
        raise ValueError("trusted source digest required")
    blobs = tuple(json.dumps(t,allow_nan=False,separators=(",",":")).encode()+b"\n" for t in case)
    bound = VerifiedPlan(*blobs,expected_source=expected_source,budget=budget)
    src,proof = json.loads(blobs[0]),json.loads(blobs[2])
    if proof["version"]!=2:
        raise ValueError("UNKNOWN: only v2 evidence")
    return bound,src,proof


def _cone(graph,parent,end,meter):
    pending,seen = [end],set()
    while pending:
        v = pending.pop()
        if v in seen or v==parent:
            continue
        meter.pay(1)
        if v<parent:
            raise ValueError("read escapes declared source")
        seen.add(v)
        pending.extend(graph.ops[v-1].args)
    return sorted(seen)


def boundary(bound,src,proof,node,meter):
    """Track all occurrences forward, without invoking the emitter or path oracle."""
    if type(node) is not int or not 1<=node<=len(bound.ends):
        raise ValueError("invalid boundary")
    layer = src["nodes"][node-1]
    if layer["op"]!="linear":
        raise ValueError("UNKNOWN: expected a linear read")
    arg, = layer["args"]
    parent = (0,*bound.ends)[arg]
    inp = proof["blocks"][arg-1]["slots"] if arg else src["input"]
    block = proof["blocks"][node-1]
    end = bound.ends[node-1]
    graph = bound.graph
    w = graph.width
    batch = src["batch"]
    matrix = layer["weights"]
    cols = len(matrix[0])
    identity = not block["tags"] and len(matrix)==cols and all(
        x==int(i==j) for i,row in enumerate(matrix) for j,x in enumerate(row))
    meter.pay(w)
    # Occurrence = physical origin, product register, source coefficient ID, value.
    values = {parent:[() if coord=="zero" else ((s,0,0,1),) for s,coord in enumerate(inp)]}
    tags = iter(block["tags"])
    for reg in _cone(graph,parent,end,meter):
        meter.pay(w)
        op = graph.ops[reg-1]
        a = values[op.args[0]]
        if op.kind=="rotate":
            values[reg] = a[op.shift:]+a[:op.shift]
        elif op.kind=="mask":
            values[reg] = [row if m else () for row,m in zip(a,op.weights,strict=True)]
        elif op.kind=="add":
            b = values[op.args[1]]
            meter.pay(sum(map(len,a))+sum(map(len,b)))
            values[reg] = [u+v for u,v in zip(a,b,strict=True)]
        elif op.kind=="mul":
            labels = next(tags)
            out = []
            for origins,coeff,label in zip(a,op.weights,labels,strict=True):
                if coeff==0:
                    out.append(())
                    continue
                meter.pay(len(origins))
                if any(t[1] for t in origins):
                    raise ValueError("UNKNOWN: nested weighted read")
                out.append(tuple((pos,reg,label,coeff) for pos,_,_,_ in origins))
            values[reg] = out
        else:
            raise ValueError("UNKNOWN: nonlinear operation inside projection")
    semantic,physical = [],[]
    need = [tuple(j for j,x in enumerate(row) if x!=0) for row in matrix]
    for s,(output,origins) in enumerate(zip(block["slots"],values[end],strict=True)):
        if output=="any":
            raise ValueError("UNKNOWN: unpromised output in requested block")
        if output=="zero":
            if origins:
                raise ValueError("nonzero path into padding")
            semantic.append(("zero",()))
            physical.append(())
            continue
        row,token = divmod(output,batch)
        actual = []
        meter.pay(len(origins))
        for pos,r,label,coefficient in origins:
            if type(inp[pos]) is not int:
                raise ValueError("unpromised live input")
            col,lane = divmod(inp[pos],batch)
            if (lane!=token or coefficient!=matrix[row][col]
                    or (not identity and (not r or label!=row*cols+col+1))):
                raise ValueError(f"slot {s} has incorrect origin or coefficient")
            actual.append(col)
        ordered = tuple(sorted(actual))
        if ordered!=need[row]:
            raise ValueError(f"slot {s} missing or duplicate contribution")
        semantic.append((output,ordered))
        physical.append(origins)
    info = dict(node=node,parent=parent,end=end,paths=sum(map(len,physical)),
                physical=digest(physical),logical=digest(semantic))
    return tuple(semantic),info


def audit(case,nodes,*,expected_source,budget=60_000_000,trace_budget=60_000_000):
    if type(trace_budget) is not int or trace_budget<1:
        raise ValueError("invalid origin budget")
    plan,src,proof = snapshot(case,expected_source,budget)
    nodes = tuple(nodes)
    if not nodes or len(set(nodes))!=len(nodes):
        raise ValueError("expected distinct boundaries")
    meter = Meter(trace_budget)
    logical,details = zip(*(boundary(plan,src,proof,k,meter) for k in nodes),strict=True)
    return logical,dict(ids=list(plan.ids),validation=plan.work,trace=trace_budget-meter.remaining,
                        blocks=list(details))


def compare(before,after,nodes,*,expected_source,**options):
    nodes = tuple(nodes)
    a,old = audit(before,nodes,expected_source=expected_source,**options)
    b,new = audit(after,nodes,expected_source=expected_source,**options)
    if a!=b:
        raise ValueError("different promised read interfaces")
    return dict(version=1,nodes=list(nodes),before=old,after=new)


def replay(before,after,nodes,receipt,*,expected_source,**options):
    rebuilt = compare(before,after,nodes,expected_source=expected_source,**options)
    # Strict JSON distinguishes true from 1 and rejects unexpected fields.
    def canonical(x):
        return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)
    if canonical(receipt)!=canonical(rebuilt):
        raise ValueError("stale or altered read evidence")
    return rebuilt
