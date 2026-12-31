"""Recover a witness for a flat, single-ciphertext fork of three permutations.

The optional LRU stores proposed layouts only. It is outside the trust boundary.
"""
from collections import OrderedDict
import json

from ..bridge import VerifiedPlan
from ..contextual import digest


class Prefixes:
    def __init__(self,capacity=32):
        if type(capacity) is not int or capacity<1:
            raise ValueError("invalid capacity")
        self.capacity = capacity
        self._layouts = OrderedDict()
        self.hits = self.misses = 0

    def infer(self,slots,ops):
        key = json.dumps([slots,ops],allow_nan=False,separators=(",",":"))
        if key in self._layouts:
            self.hits += 1
            self._layouts.move_to_end(key)
            return list(self._layouts[key])
        self.misses += 1
        result = _origins(slots,ops)
        self._layouts[key] = tuple(result)
        if len(self._layouts)>self.capacity:
            self._layouts.popitem(last=False)
        return result


def _require(ok,reason):
    if not ok:
        raise ValueError(reason)


def _permutation(x,w):
    return (type(x) is list and len(x)==w and all(type(i) is int for i in x)
            and sorted(x)==list(range(w)))


def _shape(src,target,budget):
    _require(type(budget) is int and budget>0,"invalid budget")
    w = target["width"]
    ops,ends = target["ops"],target["outputs"]
    _require(type(w) is int and w>0 and type(ops) is list and
             w*w*3+len(ops)*(w+3)<=budget,"UNKNOWN: recovery size budget")
    _require(src["batch"]==1 and src["features"]==w and _permutation(src["input"],w),
             "expected one packed permutation")
    _require(type(ends) is list and len(ends)==2 and all(type(i) is int for i in ends)
             and 0<ends[0]<ends[1]==len(ops),"expected two ordered cuts")
    _require(len(src["nodes"])==3 and len(src["outputs"])==2,"unsupported fork")
    for node,p in zip(src["nodes"],(0,1,1),strict=True):
        _require(node["op"]=="linear" and node["args"]==[p] and len(node["weights"])==w
                 and all(len(row)==w and all(k==int(i==j) for j,k in enumerate(row))
                         for i,row in enumerate(node["weights"])),"expected identity fork")
    for i,out in enumerate(src["outputs"],2):
        _require(out["node"]==i and _permutation(out["slots"],w),"expected public permutation")
    for i,ins in enumerate(ops,1):
        _require(type(ins) is list and len(ins)==3,"unsupported instruction arity")
        op,a,b = ins
        _require(type(a) is int and 0<=a<i,"bad edge")
        if op=="add":
            _require(type(b) is int and 0<=b<i,"bad addition")
        elif op=="rotate":
            _require(type(b) is int and 0<b<w,"bad rotation")
        elif op=="mask":
            _require(type(b) is list and len(b)==w and all(
                type(m) is int and m in (0,1) for m in b),"bad binary mask")
        else:
            raise ValueError("UNKNOWN: unsupported operation")


def _ancestors(ops,end,stop=0):
    stack,seen = [end],set()
    while stack:
        reg = stack.pop()
        if reg==stop or reg in seen:
            continue
        _require(reg>stop,"bypass of shared conversion")
        seen.add(reg)
        op,a,b = ops[reg-1]
        stack.append(a)
        if op=="add":
            stack.append(b)
    return seen


def _origins(slots,ops):
    # None denotes no live contribution. -1 denotes at least two,
    # even if the same coordinate arrived twice. Masks may erase either.
    values = [slots]
    for kind,a,b in ops:
        x = values[a]
        if kind=="rotate":
            v = x[b:]+x[:b]
        elif kind=="mask":
            v = [s if m else None for s,m in zip(x,b,strict=True)]
        else:
            v = [r if l is None else l if r is None else -1
                 for l,r in zip(x,values[b],strict=True)]
        values.append(v)
    _require(_permutation(values[-1],len(slots)),"shared cut lacks unique origins")
    return values[-1]


def propose(src,target,*,cache=None,budget=1_000_000):
    """Untrusted reconstruction. Do not execute without binding the whole result."""
    try:
        _shape(src,target,budget)
        ops = target["ops"]
        left,right = target["outputs"]
        common = _ancestors(ops,left) & _ancestors(ops,right)
        _require(common and max(common)<left,"no proper shared cut")
        cut = max(common)
        prefix = _ancestors(ops,cut)
        _require(prefix==common and len(prefix)==cut,"non-contiguous or ambiguous prefix")
        _ancestors(ops,left,cut)
        _ancestors(ops,right,cut)
        slots = src["input"]
        middle = (_origins(slots,ops[:cut]) if cache is None
                  else cache.infer(slots,ops[:cut]))
        blocks = [dict(end=cut,slots=middle,tags=[])]
        blocks.extend(dict(end=r,slots=list(o["slots"]),tags=[])
                      for r,o in zip((left,right),src["outputs"],strict=True))
        return dict(version=2,blocks=blocks)
    except (KeyError,IndexError,TypeError) as exc:
        raise ValueError("malformed conversion") from exc


def recover(src,target,*,expected_source,cache=None,budget=1_000_000,strategy="paths"):
    if not isinstance(expected_source,str) or digest(src)!=expected_source:
        raise ValueError("source digest mismatch")
    proof = propose(src,target,cache=cache,budget=budget)
    triple = src,target,proof
    plan = VerifiedPlan.from_case(triple,expected_source=expected_source,
                                  budget=budget,strategy=strategy)
    return plan,triple
