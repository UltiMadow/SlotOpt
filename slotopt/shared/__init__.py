"""Bounded, untrusted cut discovery and independent schedule validation.

The trusted source is a DAG of logical identity maps and aligned additions.
Target operations are binary masks, cyclic rotations and additions.
"""
from dataclasses import dataclass
import json

from ..bridge import VerifiedPlan
from ..contextual import digest
from ..demand import slot_demand
from ..ir import Op, Program
from ..validation import validate


class Unknown(ValueError):
    """Unsupported input or exhausted budget. Never permission to execute."""


class NoWitness(ValueError):
    """Search did not exhibit a witness under this grammar."""


def require(test,reason):
    if not test:
        raise NoWitness(reason)


def natural(x):
    return type(x) is int and x>=0


@dataclass
class Limit:
    work: int = 3_000_000
    candidates: int = 512
    used: int = 0
    trials: int = 0

    def __post_init__(self):
        if not all(natural(x) and x>0 for x in (self.work,self.candidates)):
            raise ValueError("invalid limit")

    def pay(self,n):
        self.used += n
        if self.used>self.work:
            raise Unknown("work budget exceeded")

    def trial(self):
        if self.trials>=self.candidates:
            raise Unknown("candidate budget exceeded")
        self.trials += 1


def parse(src,t,lim):
    try:
        width,ops,outputs = t["width"],t["ops"],t["outputs"]
        require(t.keys()=={"version","width","ops","outputs"} and type(t["version"]) is int
                and t["version"]==1,"unexpected target schema")
        nodes,pub = src["nodes"],src["outputs"]
        n,batch = src["features"],src["batch"]
        if not all(natural(x) and x for x in (width,n,batch)) or not nodes or not ops:
            raise Unknown("invalid dimensions or empty region")
        if len(nodes)>128:
            raise Unknown("too many logical nodes")
        lim.pay(width*(len(ops)+len(nodes)+1)+len(ops)**2//8+n*n*len(nodes))
        require(len(src["input"])==width and n*batch<=width,"incompatible input width")
        require(len(pub)==len(outputs)>0,"missing outputs")
        for i,node in enumerate(nodes,1):
            args = node["args"]
            require(all(natural(a) and a<i for a in args),"non-topological source")
            if node["op"]=="linear":
                w = node["weights"]
                if len(args)!=1 or len(w)!=n or any(len(row)!=n or any(
                        v!=int(a==b) for b,v in enumerate(row)) for a,row in enumerate(w)):
                    raise Unknown("only identity transfers")
            elif node["op"]!="add" or len(args)!=2:
                raise Unknown("unsupported source operation")
        for spec,r in zip(pub,outputs,strict=True):
            require(natural(spec["node"]) and 0<spec["node"]<=len(nodes)
                    and len(spec["slots"])==width and natural(r) and 0<r<=len(ops),
                    "invalid output interface")
        code = []
        for r,ins in enumerate(ops,1):
            require(type(ins) is list and len(ins)==3,"instruction arity")
            kind,a,b = ins
            require(natural(a) and a<r,"invalid predecessor")
            if kind=="rotate":
                require(natural(b) and 0<b<width,"bad shift")
                code.append(Op(kind,(a,),shift=b))
            elif kind=="mask":
                require(type(b) is list and len(b)==width and all(
                    type(v) is int and v in (0,1) for v in b),"nonbinary mask")
                code.append(Op(kind,(a,),weights=tuple(b)))
            elif kind=="add":
                require(natural(b) and b<r,"invalid addition")
                code.append(Op(kind,(a,b)))
            else:
                raise Unknown("unsupported target operation")
        try:
            graph = Program(width,tuple(code),tuple(outputs))
            graph.schedule()
        except ValueError as exc:
            raise NoWitness(str(exc)) from exc
        return graph
    except (TypeError,KeyError,IndexError) as exc:
        raise Unknown("malformed input") from exc


def _remap(ins,ids):
    op,a,b = ins
    return [op,ids[a],ids[b] if op=="add" else b]


def check_transport(original,scheduled,ids):
    """Check a bijection old -> new, independent of the scheduler and cuts."""
    n = len(original["ops"])
    require(len(ids)==n+1 and all(natural(i) for i in ids)
            and ids[0]==0 and sorted(ids)==list(range(n+1)),"invalid register bijection")
    require(original.keys()==scheduled.keys()=={"version","width","ops","outputs"}
            and original["version"]==scheduled["version"]==1
            and original["width"]==scheduled["width"] and len(scheduled["ops"])==n,
            "program header changed")
    for r,(op,a,b) in enumerate(original["ops"],1):
        require(op in ("add","rotate","mask") and natural(a) and a<r,"bad original edge")
        if op=="add":
            require(natural(b) and b<r and ids[b]<ids[r],"bad addition order")
        require(ids[a]<ids[r],"invalid reordered edge")
        ins = scheduled["ops"][ids[r]-1]
        expected = [op,ids[a],ids[b] if op=="add" else b]
        require(ins==expected and type(ins[1]) is int and
                (type(ins[2]) is int if op!="mask" else all(type(x) is int for x in ins[2])),
                "instruction changed")
    require(all(natural(v) and v<=n for v in original["outputs"]) and
            [ids[v] for v in original["outputs"]]==scheduled["outputs"],"output order changed")


def _slice(graph,end,parent,lim):
    """All paths in the actual def-use graph must stop at the parent."""
    pending,cone = [end],set()
    while pending:
        r = pending.pop()
        if r==parent or r in cone:
            continue
        require(r>parent,"edge bypasses guessed cut")
        lim.pay(1)
        cone.add(r)
        pending.extend(graph.ops[r-1].args)
    return sorted(cone)


def _ordered(t,g,cuts,lim):
    order = []
    used = set()
    for r in cuts:
        require(r not in used,"inverted source boundary")
        stack,part = [r],set()
        while stack:
            v = stack.pop()
            if not v or v in used or v in part:
                continue
            lim.pay(1)
            part.add(v)
            stack.extend(g.ops[v-1].args)
        order.extend(sorted(part))
        used.update(part)
    require(len(order)==len(g.ops),"dead instructions")
    ids = [0]*(len(order)+1)
    for new,old in enumerate(order,1):
        ids[old] = new
    scheduled = dict(version=1,width=g.width,ops=[_remap(t["ops"][r-1],ids) for r in order],
                     outputs=[ids[r] for r in g.outputs])
    check_transport(t,scheduled,ids)
    return scheduled,ids


def _merge(a,b):
    if a=="zero":
        return b
    if b=="zero":
        return a
    return "any"  # at least two paths, or an unknown contribution


def _layout(g,parent,end,inp,lim):
    values = {parent:inp}
    for v in _slice(g,end,parent,lim):
        lim.pay(g.width)
        op = g.ops[v-1]
        a = values[op.args[0]]
        if op.kind=="rotate":
            out = a[op.shift:]+a[:op.shift]
        elif op.kind=="mask":
            out = [x if m else "zero" for x,m in zip(a,op.weights,strict=True)]
        else:
            out = [_merge(x,y) for x,y in zip(a,values[op.args[1]],strict=True)]
        values[v] = out
    return values[end]


def _witness(src,g,cuts,need,ids,lim):
    ends = (0,*cuts)
    layouts = [list(src["input"])]
    blocks = []
    for i,(node,end) in enumerate(zip(src["nodes"],cuts,strict=True),1):
        args = node["args"]
        if node["op"]=="linear":
            a, = args
            values = _layout(g,ends[a],end,layouts[a],lim)
        else:
            op = g.ops[end-1]
            require(op.kind=="add" and op.args==tuple(ends[a] for a in args),"unaligned join")
            x,y = (layouts[a] for a in args)
            values = [a if a==b else "any" for a,b in zip(x,y,strict=True)]
        require(all(values[s]!="any" for s in need[end]),f"node {i} lacks a demanded origin")
        slots = [v if s in need[end] else "any" for s,v in enumerate(values)]
        layouts.append(slots)
        blocks.append(dict(end=ids[end],slots=slots,tags=[]))
    for out in src["outputs"]:
        require(layouts[out["node"]]==out["slots"],"public layout differs")
    return dict(version=2,blocks=blocks)

def _sets(g,common):
    reach = [1]
    for r,op in enumerate(g.ops,1):
        bits = reach[op.args[0]]
        if op.kind=="add":
            second = reach[op.args[1]]
            bits = bits | second if common else bits & second
        reach.append(bits | (1<<r))
    return reach


def _options(src,g,lim,common):
    # Process consumers first. Public ends and operands of source additions
    # give hard anchors. For an identity read, intersect strict dominators.
    reach = _sets(g,common)
    nodes = [None,*src["nodes"]]
    uses = [[] for _ in nodes]
    anchors = [[] for _ in nodes]
    for i,node in enumerate(nodes[1:],1):
        for side,a in enumerate(node["args"]):
            uses[a].append((i,side))
    for out,v in zip(src["outputs"],g.outputs,strict=True):
        anchors[out["node"]].append(v)
    chosen = {0:0}

    def visit(i):
        if i==0:
            yield tuple(chosen[k] for k in range(1,len(nodes)))
            return
        lim.pay(1)
        domain = (1<<(len(g.ops)+1))-2
        for r in anchors[i]:
            domain &= 1<<r
        for user,side in uses[i]:
            v = chosen[user]
            if nodes[user]["op"]=="add":
                domain &= 1<<g.ops[v-1].args[side]
            else:
                domain &= reach[v] ^ (1<<v)
        if not uses[i] and not anchors[i]:
            return
        while domain:
            r = domain.bit_length()-1
            domain ^= 1<<r
            lim.pay(1)
            if r in chosen.values() or (nodes[i]["op"]=="add" and g.ops[r-1].kind!="add"):
                continue
            chosen[i] = r
            yield from visit(i-1)
            del chosen[i]
            if common:
                break
    yield from visit(len(nodes)-1)


@dataclass(frozen=True)
class Recovery:
    plan: VerifiedPlan
    case: tuple
    cuts: tuple
    mapping: tuple
    work: int
    trials: int
    original: str

    def record(self):
        return dict(ids=list(self.plan.ids),cuts=list(self.cuts),mapping=list(self.mapping),
                    trials=self.trials,work=self.work,original=self.original,
                    evidence=self.case[2])


def recover(src,target,*,expected_source,mode="full",cuts=None,budget=3_000_000,candidates=512):
    """Return a source-bound executable snapshot. Witness discovery is incomplete."""
    if mode not in ("full","common","full_no_demand","given"):
        raise ValueError("unknown method")
    if (mode=="given")!=(cuts is not None):
        raise ValueError("supplied cuts require the reference method")
    # Snapshot before graph reasoning. Reject a mismatched trusted source.
    src,target = json.loads(json.dumps([src,target],allow_nan=False,separators=(",",":")))
    if digest(src)!=expected_source:
        raise ValueError("source digest mismatch")
    lim = Limit(budget,candidates)
    graph = parse(src,target,lim)
    need = ([range(graph.width)]*(1+len(graph.ops)) if mode=="full_no_demand"
            else slot_demand(graph))
    options = [tuple(cuts)] if cuts is not None else _options(src,graph,lim,mode=="common")
    last = "no compatible cuts"
    for ends in options:
        lim.trial()
        try:
            require(len(ends)==len(src["nodes"]) and all(
                natural(v) and 0<v<=len(graph.ops) for v in ends)
                and len(set(ends))==len(ends),"invalid cuts")
            for spec,v in zip(src["outputs"],graph.outputs,strict=True):
                require(ends[spec["node"]-1]==v,"incorrect public cut")
            scheduled,ids = _ordered(target,graph,ends,lim)
            proof = _witness(src,graph,ends,need,ids,lim)
            triple = src,scheduled,proof
            verdict = validate(*triple,budget=lim.work-lim.used)
            lim.pay(verdict.work)
            if verdict.status=="UNKNOWN":
                raise Unknown(verdict.detail)
            require(verdict.status=="ACCEPT",verdict.detail)
        except NoWitness as exc:
            last = str(exc)
            continue
        plan = VerifiedPlan.from_case(triple,expected_source=expected_source,budget=lim.work)
        lim.pay(plan.work)
        return Recovery(plan,triple,ends,tuple(ids),lim.used,lim.trials,digest(target))
    raise NoWitness(last)


def replay(src,target,record,*,expected_source,budget=3_000_000):
    """Rebuild the mapped program, revalidate the original schedule and every ID."""
    require(digest(target)==record["original"],"stale original")
    graph = parse(src,target,Limit(budget))
    ids = record["mapping"]
    n = len(graph.ops)
    require(len(ids)==n+1 and all(natural(i) and i<=n for i in ids),"bad schedule")
    ops = [None]*n
    for r,ins in enumerate(target["ops"],1):
        ops[ids[r]-1] = _remap(ins,ids)
    scheduled = dict(version=1,width=graph.width,ops=ops,outputs=[ids[r] for r in graph.outputs])
    check_transport(target,scheduled,ids)
    proof = record["evidence"]
    plan = VerifiedPlan.from_case((src,scheduled,proof),expected_source=expected_source,budget=budget)
    require(plan.source_id==expected_source and list(plan.ids)==record["ids"],"changed snapshot")
    require(all(natural(v) and 1<=v<=n for v in record["cuts"]) and
            tuple(ids[v] for v in record["cuts"])==plan.ends,"cut binding changed")
    return plan
