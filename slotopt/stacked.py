"""Side-by-side plaintext matrices applied to a repeated encrypted input."""

import numpy as np

from .ir import Builder


def compile_stacked(weights, layout, b):
    """Evaluate Q, K, V and a duplicate K, then unpack three repeated outputs."""
    n, batch, slots = layout.n, layout.batch, layout.slots
    if layout.replication != 1 or slots % (4*n*batch):
        raise ValueError("stacked packing requires complete groups of four ordinary input tiles")
    w = np.asarray(weights)
    if w.shape != (3, n, n) or type(b) is not int or not 1 <= b <= n:
        raise ValueError("expected three square projections and b in [1,n]")
    graph = Builder(slots)
    feature = np.arange(slots) // batch
    row = feature % n
    projection = np.array([0, 1, 2, 1])[(feature // n) % 4]
    small = [graph.rotate(graph.x, i*batch) for i in range(b)]
    packed = None
    for s in range(0, n, b):
        subtotal = None
        for k in range(s, min(n, s+b)):
            diagonal = w[projection, row, (row+k) % n]
            # Undo the outer step across the entire diagonal, including tile changes.
            term = graph.mul(small[k-s], np.roll(diagonal, s*batch))
            subtotal = term if subtotal is None else graph.add(subtotal, term)
        block = graph.rotate(subtotal, s*batch)
        packed = block if packed is None else graph.add(packed, block)

    outputs = []
    for p in range(3):
        y = graph.mul(packed, (projection == p).astype(int), mask=True)
        y = graph.add(y, graph.rotate(y, n*batch))
        if p != 1:  # K was already present every other tile.
            y = graph.add(y, graph.rotate(y, 2*n*batch))
        outputs.append(y)
    return graph.finish(*outputs)
