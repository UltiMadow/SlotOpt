"""Side-by-side plaintext matrices applied to a repeated encrypted input."""

import numpy as np

from .ir import Builder


TILES = {1: (0, 0, 0, 0), 2: (0, 1, 0, 1), 3: (0, 1, 2, 1), 4: (0, 1, 2, 3)}


def compile_stacked(weights, layout, b):
    """Evaluate up to four projections side by side and restore repeated outputs."""
    return _stacked(weights, layout, b, split=True)


def compile_stacked_packed(weights, layout, b):
    """Return a single register in TILES order, before any output separation.

    For three matrices the fourth tile repeats matrix 1 (zero-based).
    No slot is implicitly zero or free. A consumer may ignore a duplicate.
    """
    return _stacked(weights, layout, b, split=False)


def _stacked(weights, layout, b, *, split):
    n, batch, slots = layout.n, layout.batch, layout.slots
    if layout.replication != 1 or slots % (4*n*batch):
        raise ValueError("stacked packing requires complete groups of four ordinary input tiles")
    w = np.asarray(weights)
    if (w.ndim != 3 or len(w) not in TILES or w.shape[1:] != (n, n)
            or type(b) is not int or not 1 <= b <= n):
        raise ValueError("expected one to four square projections and b in [1,n]")
    tiles = TILES[len(w)]
    graph = Builder(slots)
    feature = np.arange(slots) // batch
    row = feature % n
    projection = np.array(tiles)[(feature // n) % 4]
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

    if not split or len(w) == 1:
        return graph.finish(packed)
    outputs = []
    for p in range(len(w)):
        y = graph.mul(packed, (projection == p).astype(int), mask=True)
        y = graph.add(y, graph.rotate(y, n*batch))
        if tiles.count(p) == 1:  # A duplicated projection already occupied alternate tiles.
            y = graph.add(y, graph.rotate(y, 2*n*batch))
        outputs.append(y)
    return graph.finish(*outputs)
