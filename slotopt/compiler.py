"""Lower single-input projections to slot operations with explicit layouts."""

from dataclasses import dataclass

import numpy as np

from .ir import Builder, Program


@dataclass(frozen=True)
class Layout:
    n: int
    batch: int
    slots: int
    replication: int = 1

    def __post_init__(self):
        r = self.replication
        if any(type(k) is not int or k <= 0 for k in (self.n, self.batch, self.slots, r)):
            raise ValueError("layout dimensions must be positive integers")
        if r & (r - 1) or self.n % r or self.slots % (self.n * r * self.batch):
            raise ValueError("replication must be a power of two dividing n, with whole periods")

    def pack(self, x):
        """Slot t holds X[floor(t/(B*r)) mod n, t mod B]."""
        a = np.asarray(x)
        if a.shape != (self.n, self.batch):
            raise ValueError("expected a feature-by-token matrix")
        period = np.repeat(a, self.replication, axis=0).ravel()
        return np.tile(period, self.slots // period.size)

    def expected(self, projected):
        """Output is always tile(W @ X) with token as the fast axis."""
        y = np.asarray(projected)
        if y.ndim != 3 or y.shape[1:] != (self.n, self.batch):
            raise ValueError("expected projection-by-feature-by-token output")
        return np.tile(y.reshape(len(y), -1), (1, self.slots // (self.n * self.batch)))


def share_rotations(graph: Program) -> Program:
    """Merge identical rotations by source ID and normalized offset only."""
    ids = [0]
    out = Builder(graph.width)
    seen = {}
    for op in graph.ops:
        x = ids[op.args[0]]
        if op.kind == "rotate":
            key = x, op.shift
            if key not in seen:
                seen[key] = out.rotate(x, op.shift)
            reg = seen[key]
        elif op.kind == "add":
            reg = out.add(x, ids[op.args[1]])
        elif op.kind == "square":
            reg = out.square(x)
        else:
            reg = out.mul(x, op.weights, mask=op.kind == "mask")
        ids.append(reg)
    return out.finish(*(ids[i] for i in graph.outputs))


def _weights(weights, layout):
    w = np.asarray(weights)
    if w.ndim != 3 or len(w) == 0 or w.shape[1:] != (layout.n, layout.n):
        raise ValueError("expected one or more square matrices of the layout dimension")
    return w


def row_dots(weights, layout):
    """Diagnostic baseline. Returns m*n ciphertexts, one per output row."""
    n, batch = layout.n, layout.batch
    if layout.replication != 1 or n & (n-1):
        raise ValueError("row reduction requires power-of-two n and unreplicated features")
    b = Builder(layout.slots)
    col = np.arange(layout.slots) // batch % n
    outputs = []
    for matrix in _weights(weights, layout):
        for row in matrix:
            y = b.mul(b.x, row[col])
            for bit in range(n.bit_length()-1):
                y = b.add(y, b.rotate(y, batch << bit))
            outputs.append(y)
    return b.finish(*outputs)


def lower_projections(builder, x, weights, layout, baby, *, shifted=False):
    """Emit independent BSGS projections from register x in the requested layout."""
    n, batch, r = layout.n, layout.batch, layout.replication
    terms = n // r
    if type(baby) is not int or not 1 <= baby <= terms:
        raise ValueError("baby width must be in [1, n/r]")
    if builder.width != layout.slots:
        raise ValueError("layout does not fit graph")
    j = np.arange(layout.slots) // batch
    stride = batch if shifted else batch * r
    outputs = []
    for matrix in _weights(weights, layout):
        # Each block of r slots serves r output rows at the same feature.
        small = [builder.rotate(x, k * stride) for k in range(baby)]
        y = None
        for s in range(0, terms, baby):
            part = None
            for k in range(s, min(s + baby, terms)):
                # A rotation crossing a tile boundary changes the source tile.
                column = j+k + terms*((j+k)//n) if shifted else j//r + k
                d = matrix[j % n, column % n]
                # Offline right rotation compensates the online giant left step.
                term = builder.mul(small[k - s], np.roll(d, s * stride))
                part = term if part is None else builder.add(part, term)
            group = builder.rotate(part, s * stride)
            y = group if y is None else builder.add(y, group)
        # Combine the r disjoint partial sums while preserving token lanes.
        for bit in range(r.bit_length()-1):
            y = builder.add(y, builder.rotate(y, (n * batch) << bit))
        outputs.append(y)
    return outputs


def compile_projections(weights, layout, baby=None, *, share=True):
    """r=1,baby=n is diagonal. r=n,baby=1 is full column packing."""
    if baby is None:
        baby = layout.n // layout.replication
    b = Builder(layout.slots)
    graph = b.finish(*lower_projections(b, b.x, weights, layout, baby))
    return share_rotations(graph) if share else graph
