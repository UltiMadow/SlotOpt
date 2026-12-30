"""Materialize a selected graph with physical register sharing. Untrusted."""

from collections import Counter

import numpy as np

from .chain_kernels import emit, shifts, slots
from .lowering import Export, labels


def lower(dag, plan, source):
    out = Export(dag.width)
    out.witness["version"] = 2
    ops = out.program["ops"]
    conversions, rotations = {}, {}

    def put(*ins):
        ops.append(list(ins))
        return len(ops)

    def rotate(r, k):
        if not k:
            return r
        if dag.share and (r, k) in rotations:
            return rotations[r, k]
        result = put("rotate", r, k)
        rotations[r, k] = result
        return result

    def route(p, dst):
        r = out.ends[p]
        src = plan.choices[p-1].dst if p else "periodic"
        if src == dst:
            return r
        if dag.share and (r, dst) in conversions:
            return conversions[r, dst]
        steps = shifts(src, dst, dag.n)
        tiles = np.arange(dag.width)//(dag.n*dag.batch) % len(steps)
        for i, k in enumerate(steps):
            term = put("mask", rotate(r, k*dag.batch), (tiles == i).astype(int).tolist())
            y = term if not i else put("add", y, term)
        conversions[r, dst] = y
        return y

    for i, (node, c) in enumerate(zip(dag.nodes, plan.choices, strict=True), 1):
        op, *args = node
        names = slots(c.dst, dag.sizes[i], dag.n, dag.batch)
        if c.edge is None:
            put(op, *(route(p, c.dst) for p in args))
            out.cut(names, [])
            continue
        ids = [route(args[0], c.edge.src)]
        actual = emit(c.edge, op, dag.n, dag.batch)
        formal = emit(c.edge, labels(op), dag.n, dag.batch)
        tags = []
        for a, b in zip(actual.ops, formal.ops, strict=True):
            if (a.kind, a.args, a.shift) != (b.kind, b.args, b.shift):
                raise ValueError("formal kernel topology changed")
            regs = [ids[p] for p in a.args]
            if a.kind == "rotate":
                reg = rotate(regs[0], a.shift)
            elif a.kind in ("mask", "mul"):
                reg = put(a.kind, *regs, np.asarray(a.weights).tolist())
                if a.kind == "mul":
                    tags.append(np.asarray(b.weights).tolist())
            else:
                reg = put(a.kind, *regs)
            ids.append(reg)
        if actual.outputs != (len(actual.ops),) or ids[-1] != len(ops):
            raise ValueError("missing final physical result")
        out.cut(names, tags)
    return out.finish(source)


def recount(graph, prices, mixed):
    """Independent whole-program price using actual uses and operand levels."""
    depths = graph.depths()
    rotations = Counter(o.args[0] for o in graph.ops if o.kind == "rotate")
    total = 0
    for r, count in rotations.items():
        row = prices[depths[r]]
        total += row["rotate"] if count == 1 else row["prep"]+count*row["fast"]
    for op in graph.ops:
        if op.kind == "rotate":
            continue
        a, b = depths[op.args[0]], depths[op.args[-1]]
        if op.kind == "add" and a != b:
            total += mixed[f"{a},{b}"]
        else:
            total += prices[a]["mul" if op.kind == "mask" else op.kind]
    return total
