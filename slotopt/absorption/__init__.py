"""Untrusted selective distribution over one masked rotation sum per linear read.

Callers bind both the original and the completed artifact to a trusted source.
Nothing here changes the validator or authorizes execution.
"""
from dataclasses import dataclass
from itertools import combinations

from ..bridge import VerifiedPlan


@dataclass(frozen=True)
class Read:
    node: int
    parent: int
    route: int
    products: tuple
    terms: tuple


def arguments(op):
    return op[1:3] if op[0]=="add" else op[1:2]


def _terms(ops,r,parent):
    pending = [r]
    terms = []
    while pending:
        v = pending.pop()
        if v<=parent:
            return ()
        ins = ops[v-1]
        if ins[0]=="add":
            pending.extend(reversed(ins[1:]))
            continue
        if ins[0]!="mask":
            return ()
        _,a,m = ins
        if a==parent:
            k = 0
        elif a>parent and ops[a-1][:2]==["rotate",parent]:
            k = ops[a-1][2]
        else:
            return ()
        terms.append((k,tuple(m)))
    return tuple(terms) if len(terms)>1 else ()


def reads(case):
    """Recognize an already validated v2 slice from actual instructions and cuts."""
    src,program,proof = case
    if proof["version"]!=2:
        return {}
    ops = program["ops"]
    ends = [0]+[b["end"] for b in proof["blocks"]]
    results = {}
    for i,node in enumerate(src["nodes"],1):
        if node["op"]!="linear":
            continue
        arg, = node["args"]
        parent = ends[arg]
        slots = proof["blocks"][arg-1]["slots"] if arg else src["input"]
        if slots!=list(range(src["features"]*src["batch"]))*4:
            continue
        block = proof["blocks"][i-1]
        products = []
        root = None
        for reg in range(ends[i-1]+1,ends[i]+1):
            ins = ops[reg-1]
            if ins[0]!="mul":
                continue
            a = ins[1]
            if a>parent and ops[a-1][0]=="rotate":
                _,a,k = ops[a-1]
            else:
                k = 0
            if root is not None and a!=root:
                break
            root = a
            products.append((reg,k))
        else:
            if not products or len(products)!=len(block["tags"]):
                continue
            terms = _terms(ops,root,parent)
            if terms:
                results[i] = Read(i,parent,root,tuple(products),terms)
    return results


def subsets(items):
    keys = tuple(items)
    for count in range(len(keys)+1):
        yield from combinations(keys,count)


def _compact(src,ops,blocks):
    # The output order is part of the source. Keep all logical block ends.
    todo = [b["end"] for b in blocks]
    live = {0}
    while todo:
        v = todo.pop()
        if v not in live:
            live.add(v)
            todo.extend(arguments(ops[v-1]))
    ids = {v:i for i,v in enumerate(sorted(live))}
    tape = []
    for v,op in enumerate(ops,1):
        if v in live:
            args = arguments(op)
            tape.append([op[0],*(ids[a] for a in args),*op[1+len(args):]])
    blocks = [b | dict(end=ids[b["end"]]) for b in blocks]
    ends = [0]+[b["end"] for b in blocks]
    target = dict(version=1,width=len(src["input"]),ops=tape,
                  outputs=[ends[x["node"]] for x in src["outputs"]])
    return src,target,dict(version=2,blocks=blocks)


def distribute(case,selected):
    """Rewrite only selected 1-based source consumers. Result is still untrusted."""
    selected = tuple(selected)
    if not selected:
        return case
    eligible = reads(case)
    if (any(type(k) is not int or k not in eligible for k in selected)
            or len(set(selected))!=len(selected)):
        raise ValueError("expected distinct eligible linear consumers")
    src,program,proof = case
    width = program["width"]
    period = src["features"]*src["batch"]
    ops,blocks = [],[]
    ids,rotations = {0:0},{}

    def put(*args):
        ops.append(list(args))
        return len(ops)

    def rotate(a,k):
        if not k:
            return a
        if (a,k) not in rotations:
            rotations[a,k] = put("rotate",a,k)
        return rotations[a,k]

    start = 0
    for i,block in enumerate(proof["blocks"],1):
        edit = eligible[i] if i in selected else None
        products = dict(edit.products) if edit else {}
        old_tags = iter(block["tags"])
        tags = []
        for v in range(start+1,block["end"]+1):
            op = program["ops"][v-1]
            if op[0]=="rotate":
                ids[v] = rotate(ids[op[1]],op[2])
            elif op[0]=="mul":
                tag = next(old_tags)
                if v not in products:
                    ids[v] = put("mul",ids[op[1]],op[2])
                    tags.append(tag)
                    continue
                # A baby rotation k moves both the selector and its input.
                # The giant-step adjustment is already in the old plaintext.
                k = products[v]
                result = None
                for shift,mask in edit.terms:
                    moved = mask[k:]+mask[:k]
                    weights = [w if m else 0 for w,m in zip(op[2],moved,strict=True)]
                    if not any(weights):
                        continue
                    wire = rotate(ids[edit.parent],(shift+k)%period)
                    term = put("mul",wire,weights)
                    tags.append([t if m else 0 for t,m in zip(tag,moved,strict=True)])
                    result = term if result is None else put("add",result,term)
                if result is None:
                    result = put("mul",ids[edit.parent],[0]*width)
                    tags.append([0]*width)
                ids[v] = result
            else:
                args = arguments(op)
                ids[v] = put(op[0],*(ids[a] for a in args),*op[1+len(args):])
        start = block["end"]
        blocks.append(dict(end=ids[start],slots=block["slots"],tags=tags))
    return _compact(src,ops,blocks)


def checked(case,selected,*,expected_source,budget=60_000_000):
    """Recheck both endpoints before returning the exact immutable candidate."""
    VerifiedPlan.from_case(case,expected_source=expected_source,budget=budget)
    triple = distribute(case,selected)
    plan = VerifiedPlan.from_case(triple,expected_source=expected_source,budget=budget)
    return plan,triple
