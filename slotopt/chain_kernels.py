"""One-vector kernels and additive cost tables for the chain search."""

from collections import Counter

import numpy as np

from .chain_search import Edge
from .compiler import Layout
from .ir import Builder
from .lowering import split_down


P = "periodic"
WIDE = ("blocks", "stripes")


def copies(layout):
    return {"periodic": 1, "shift2": 2, "shift4": 4, "blocks": 4, "stripes": 4}[layout]


def layouts(size, n):
    if size == n:
        return (P,) + tuple(f"shift{r}" for r in (2, 4) if n % r == 0)
    if size in (3*n, 4*n):
        return WIDE
    raise ValueError("expected feature width n, 3n or 4n")


def rows(name, size, n):
    """Physical row to logical feature. -1 denotes a private spare position."""
    j = np.arange(4*n)
    if name in WIDE:
        groups = size//n
        values = j if name == "blocks" else (j % groups)*n + j//groups
        return np.where(j < size, values, -1)
    r = copies(name)
    return (j + (j//n % r)*(n//r)) % n


def slots(name, size, n, batch):
    return ["any" if row < 0 else int(row)*batch+t
            for row in rows(name, size, n) for t in range(batch)]


def shifts(src, via, n):
    """For each destination tile group choose a physical copy of its feature."""
    if src == via:
        return ()
    r = max(copies(src), copies(via))
    if src == P:
        return tuple(i*(n//r) for i in range(r))
    return tuple((-i % r)*n for i in range(r))


def _terms(via, n):
    return n if via in WIDE else n//copies(via)


def _indices(shape, via, dst, n, k):
    m, d = shape
    row = rows(dst, m, n)
    col = np.roll(rows(via, d, n), -k)
    return row, col


def _active(matrix, via, dst, n):
    used = []
    for k in range(_terms(via, n)):
        row, col = _indices(matrix.shape, via, dst, n, k)
        valid = (row >= 0) & (col >= 0)
        if np.any(matrix[row[valid], col[valid]] != 0):
            used.append(k)
    # Keep a real zero product for a zero matrix, including its depth.
    return tuple(used) or (0,)


def _edge(n, batch, src, via, dst, b, active, split=0):
    counts = Counter()
    keys = set()
    convert = shifts(src, via, n)
    base = int(bool(convert))

    def rotations(steps, level, same, times=1):
        steps = set(steps)-{0}
        keys.update(s*batch for s in steps)
        if same and len(steps) > 1:
            counts[level, "prep"] += times
            counts[level, "fast"] += times*len(steps)
        else:
            counts[level, "rotate"] += times*len(steps)

    if split:
        base = 1
        counts[0, "mul"] += split
        counts[1, "add"] += 2*split
        rotations((n, 2*n), 1, False, split)
    elif convert:
        rotations(convert, 0, True)
        counts[0, "mul"] += len(convert)
        counts[1, "add"] += len(convert)-1

    times = split or 1
    rotations((k % b for k in active), base, True, times)
    rotations((k-k % b for k in active), base+1, False, times)
    counts[base, "mul"] += times*len(active)
    counts[base+1, "add"] += times*len(active)-1
    if not split:
        folds = tuple(n << i for i in range(copies(via).bit_length()-1))
        rotations(folds, base+1, False)
        counts[base+1, "add"] += len(folds)
    charges = tuple((d, kind, v) for (d, kind), v in sorted(counts.items()) if v)
    return Edge(src, dst, "split" if split else "diagonal", via, b,
                base+1, frozenset(keys), charges, active)


def linear_edges(matrix, n, batch, widths):
    m, d = matrix.shape
    if n not in (m, d):
        raise ValueError("a wide-to-wide linear kernel is unsupported")
    active = {}
    for src in layouts(d, n):
        for dst in layouts(m, n):
            # Periodic input can generate any destination. Shifted and wide
            # inputs fold contributions from several tiles to a periodic result.
            vias = [src]
            if src == P and dst == P:
                vias.extend(layouts(n, n)[1:])
            elif src not in WIDE and src != P:
                vias.append(P)
            for via in vias:
                if via != P and dst != P:
                    continue
                if (via, dst) not in active:
                    active[via, dst] = _active(matrix, via, dst, n)
                for b in widths:
                    if b <= _terms(via, n):
                        yield _edge(n, batch, src, via, dst, b, active[via, dst])
            if src == "blocks":
                for b in widths:
                    yield _edge(n, batch, src, src, dst, b, tuple(range(n)), split=d//n)


def square_edges(size, n):
    for name in layouts(size, n):
        yield Edge(name, name, "square", name, 0, 1, frozenset(), ((0, "square", 1),))


def emit(edge, matrix, n, batch):
    """Apply the same active offsets to actual weights and to formal labels."""
    width = 4*n*batch
    if edge.kernel == "split":
        return split_down(matrix, Layout(n, batch, width), edge.baby)
    builder = Builder(width)
    x = builder.x
    convert = shifts(edge.src, edge.via, n)
    if convert:
        tile = np.arange(width)//(n*batch) % len(convert)
        for i, k in enumerate(convert):
            term = builder.mul(builder.rotate(0, k*batch), (tile == i).astype(int), mask=True)
            x = term if i == 0 else builder.add(x, term)
    b = edge.baby
    babies = {k: builder.rotate(x, k*batch) for k in sorted({i % b for i in edge.active})}
    sums = {}
    for k in edge.active:
        s = k-k % b
        row, col = _indices(matrix.shape, edge.via, edge.dst, n, k)
        diagonal = np.where((row >= 0) & (col >= 0), matrix[row, col], 0)
        # Invert the giant step on the plaintext. A label run takes the same path.
        weights = np.repeat(np.roll(diagonal, s), batch)
        part = builder.mul(babies[k % b], weights)
        sums[s] = part if s not in sums else builder.add(sums[s], part)
    y = None
    for s, subtotal in sums.items():
        block = builder.rotate(subtotal, s*batch)
        y = block if y is None else builder.add(y, block)
    for bit in range(copies(edge.via).bit_length()-1):
        y = builder.add(y, builder.rotate(y, (n*batch) << bit))
    return builder.finish(y)


def graph_charges(graph):
    """Recount the actual DAG, grouping hoisted rotations by physical register."""
    depths = graph.depths()
    rotations = Counter(op.args[0] for op in graph.ops if op.kind == "rotate")
    counts = Counter()
    for src, uses in rotations.items():
        if uses > 1:
            counts[depths[src], "prep"] += 1
    for op in graph.ops:
        src = op.args[0]
        kind = "mul" if op.kind == "mask" else op.kind
        if kind == "rotate" and rotations[src] > 1:
            kind = "fast"
        counts[depths[src], kind] += 1
    return counts
