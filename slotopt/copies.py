"""Prune complete producer diagonals using all physical consumer reads."""

from dataclasses import replace

import numpy as np

from .chain_kernels import P, emit, linear_edges, slots
from .dag import source_for
from .demand import input_demand, slot_demand
from .lowering import Export


def retained(edge, matrix, n, batch, needed):
    """The diagonal emitter visits weight products in active-offset order."""
    graph = emit(edge, matrix, n, batch)
    demand = slot_demand(graph, (needed,))
    products = [(i, op) for i, op in enumerate(graph.ops, 1) if op.kind == "mul"]
    keep = tuple(k for k, (r, op) in zip(edge.active, products, strict=True)
                 if any(op.weights[j] != 0 for j in demand[r]))
    # Keep a concrete zero-contribution term for a zero observable map.
    return keep or edge.active[:1]


def direct(matrix, n, batch, b, src, dst):
    return next(e for e in linear_edges(matrix, n, batch, (b,))
                if e.src == e.via == src and e.dst == dst and e.kernel == "diagonal")


def export_copies(w, consumers, batch, b, layout="shift4", *, relax=False):
    """Compile H=W X, Z=H², and ordered public outputs U_i Z.

    Public layouts are periodic. Only the intermediate copies can be free.
    This untrusted pass returns a candidate triple for independent validation.
    """
    w = np.asarray(w)
    consumers = tuple(map(np.asarray, consumers))
    n = len(w)
    if (not consumers or any(m.shape != (n, n) for m in (w, *consumers))
            or batch < 1 or layout not in (P, "shift2", "shift4")):
        raise ValueError("expected square maps, positive batch and a narrow layout")
    r = {P: 1, "shift2": 2, "shift4": 4}[layout]
    if n % r or not 1 <= b <= n//r:
        raise ValueError("incompatible shift count or baby width")
    nodes = [(w, 0), ("square", 1), *((u, 2) for u in consumers)]
    src = source_for(n, batch, nodes, range(3, len(nodes)+1))
    export = Export(4*n*batch)
    producer = direct(w, n, batch, b, P, layout)
    edges = [direct(u, n, batch, b, layout, P) for u in consumers]
    contract = slots(layout, n, n, batch)
    if relax:
        # Square is slotwise. Backpropagate the union across it unchanged.
        needed = set()
        for edge, u in zip(edges, consumers, strict=True):
            needed.update(input_demand(emit(edge, u, n, batch)))
        active = retained(producer, w, n, batch, needed)
        producer = replace(producer, active=active)
        contract = [v if j in needed else "any" for j, v in enumerate(contract)]
    export.linear(0, w, lambda m: emit(producer, m, n, batch), contract)
    export.pointwise("square", [1], contract)
    for edge, u in zip(edges, consumers, strict=True):
        export.linear(2, u, lambda m: emit(edge, m, n, batch), src["input"])
    return export.finish(src)
