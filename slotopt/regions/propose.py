"""Untrusted proposals for ordered, single-ciphertext blocks with integer weights."""
from ..demand import slot_demand
from ..ir import Op, Program
from ..shared import Unknown, NoWitness, natural, require, _sets, _slice
from ..validation import fields, vector


def program(t,lim):
    fields(t,"version","width","ops","outputs")
    require(natural(t["version"]) and t["version"]==1 and type(t["ops"]) is list and
            type(t["outputs"]) is list,"invalid tape")
    w,n = t["width"],len(t["ops"])
    lim.pay((n+1)*w+n*n//8)
    ops = []
    for i,ins in enumerate(t["ops"],1):
        require(type(ins) is list and ins,"bad instruction")
        k = ins[0]
        vector(ins,2 if k=="square" else 3)
        a,b = ins[1],ins[-1]
        if k in ("mask","mul"):
            vector(b,w)
            if not all(type(x) is int and x.bit_length()<=53 for x in b):
                raise Unknown("integer coefficients only")
            op = Op(k,(a,),weights=tuple(b))
        elif k=="rotate":
            op = Op(k,(a,),shift=b)
        elif k in ("square","add"):
            op = Op(k,tuple(ins[1:]))
        else:
            raise Unknown("unsupported target")
        ops.append(op)
    g = Program(w,tuple(ops),tuple(t["outputs"]))
    g.schedule()
    return g


def options(s,g,lim):
    dom = _sets(g,False)
    nodes = [None,*s["nodes"]]
    fixed = [[] for _ in nodes]
    uses = [[] for _ in nodes]
    require(len(s["outputs"])==len(g.outputs),"output count")
    for spec,r in zip(s["outputs"],g.outputs,strict=True):
        fixed[spec["node"]].append(r)
    for i,node in enumerate(nodes[1:],1):
        for side,p in enumerate(node["args"]):
            uses[p].append((i,side))
    ends = [0]*len(nodes)

    def visit(i,high):
        if not i:
            yield tuple(ends)
            return
        lim.pay(1)
        bits = (1<<high)-2
        for r in fixed[i]:
            bits &= 1<<r
        for user,side in uses[i]:
            end = ends[user]
            if nodes[user]["op"]=="linear":
                bits &= dom[end] ^ (1<<end)
            else:
                bits &= 1<<g.ops[end-1].args[side]
        while bits:
            lim.pay(1)
            r = bits.bit_length()-1
            bits ^= 1<<r
            if nodes[i]["op"]!="linear" and g.ops[r-1].kind!=nodes[i]["op"]:
                continue
            ends[i] = r
            yield from visit(i-1,r)
    yield from visit(len(nodes)-1,len(g.ops)+1)


def reads(g,parent,r,s,inp,batch,lim):
    """All nonzero paths. Include the product register AND its physical slot."""
    stack = [(r,s,None)]
    result = {}
    while stack:
        lim.pay(1)
        r,s,weight = stack.pop()
        if r==parent:
            key = inp[s]
            if key=="zero":
                continue
            require(type(key) is int,"free input reached")
            col,lane = divmod(key,batch)
            require(col not in result,"duplicate feature")
            result[col] = (lane,weight)
            continue
        require(r>parent,"bypass")
        op = g.ops[r-1]
        a = op.args[0]
        if op.kind=="add":
            stack.append((op.args[1],s,weight))
        elif op.kind=="rotate":
            s = (s+op.shift)%g.width
        elif op.kind in ("mask","mul"):
            if not op.weights[s]:
                continue
            if op.kind=="mul":
                require(weight is None,"nested weight")
                weight = (r,s,op.weights[s])
        else:
            raise NoWitness("unmatched square")
        stack.append((a,s,weight))
    return result


def linear(g,parent,end,inp,matrix,batch,demand,public,lim):
    cone = _slice(g,end,parent,lim)
    products = [r for r in cone if g.ops[r-1].kind=="mul"]
    w = len(matrix[0])
    lim.pay(len(matrix)*w+g.width*(1+len(products)))
    rows,labels = {},{0:0}
    for i,row in enumerate(matrix):
        key = tuple((j,v) for j,v in enumerate(row) if v)
        rows.setdefault(key,[]).append(i)
        for j,v in key:
            labels.setdefault(v,i*w+j+1)
    tags = {}
    for r in products:
        require(all(v in labels for v in g.ops[r-1].weights),"unknown multiplier")
        tags[r] = [labels[v] for v in g.ops[r-1].weights]
    assignments = {}
    slots = ["any"]*g.width
    for s in sorted(demand):
        entries = reads(g,parent,end,s,inp,batch,lim)
        if not entries:
            slots[s] = "zero"
            continue
        lanes = {v[0] for v in entries.values()}
        require(len(lanes)==1,"mixed batch")
        lane, = lanes
        row = []
        for j,(_,point) in sorted(entries.items()):
            require(bool(products)==(point is not None),"missing weight")
            row.append((j,point[2] if point else 1))
        matches = rows.get(tuple(row),[])
        require(matches,"no source row")
        i = matches[0]
        if public is not None:
            require(type(public[s]) is int and public[s]//batch in matches,"public row")
            i = public[s]//batch
        slots[s] = i*batch+lane
        if products:
            for j,(_,point) in entries.items():
                r,k,_ = point
                tag = i*w+j+1
                require(assignments.setdefault((r,k),tag)==tag,"shared label conflict")
                tags[r][k] = tag
    return slots,list(tags.values()),"default" if products else "sum"


def proposals(s,g,lim):
    needs = slot_demand(g)
    public = {o["node"]:o["slots"] for o in s["outputs"]}
    for ends in options(s,g,lim):
        lim.trial()
        layouts = [s["input"]]
        blocks = []
        try:
            for i,node in enumerate(s["nodes"],1):
                end = ends[i]
                args = node["args"]
                a = args[0]
                if node["op"]=="linear":
                    slots,tags,rule = linear(g,ends[a],end,layouts[a],node["weights"],
                                            s["batch"],needs[end],public.get(i),lim)
                else:
                    lim.pay(g.width)
                    require(g.ops[end-1].args==tuple(ends[p] for p in args),"join wiring")
                    slots = [layouts[a][k] if k in needs[end] else "any" for k in range(g.width)]
                    tags,rule = [],"default"
                layouts.append(slots)
                blocks.append(dict(end=end,slots=slots,tags=tags,rule=rule))
        except NoWitness:
            continue
        yield dict(version=3,blocks=blocks)
