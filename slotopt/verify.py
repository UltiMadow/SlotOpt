"""Exact translation validation for bounded, rational, linear slot programs."""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np

from .runtime import Prepared


def _rational(value):
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Fraction):
        return value
    raise TypeError("verification requires explicit integers or fractions, not floating-point weights")


class Symbolic:
    """Rows are physical slots. Columns are logical input coefficients."""

    def encode(self, weights):
        return np.array([_rational(w) for w in weights], dtype=object)[:, None]

    def rotate(self, x, k):
        return np.roll(x, -k, axis=0)

    def mul(self, x, w):
        return x * w

    def add(self, x, y):
        return x + y


@dataclass(frozen=True)
class Counterexample:
    feature: int
    token: int
    projection: int
    slot: int
    expected: object
    actual: object

    def input(self, layout):
        x = np.zeros((layout.n, layout.batch), dtype=int)
        x[self.feature, self.token] = 1
        return x


def verify(graph, weights, layout, *, blocked=False, chunk=16, budget=1_048_576):
    """Return None on exact equality or a concrete input witnessing a mismatch.

    The input layout describes the graph boundary, not an internal replication.
    Output slots always repeat (feature, token), except for blocked diagnostics.
    Budget limits total input/slot pairs, not OpenFHE parameters or security.
    """
    n, batch, slots = layout.n, layout.batch, layout.slots
    if any(op.kind == "square" for op in graph.ops):
        raise ValueError("linear basis checks cannot verify square, use slotopt.replay")
    if slots != graph.width or chunk <= 0 or len(graph.outputs) == 0:
        raise ValueError("incompatible graph width or chunk")
    if slots * n * batch > budget:
        raise ValueError("exact verification exceeds the configured slot/column budget")
    w = np.array(weights, dtype=object)
    if w.shape != (len(graph.outputs), n, n):
        raise ValueError("expected one weight matrix per output")
    for idx, element in np.ndenumerate(w):
        w[idx] = _rational(element)
    t = np.arange(slots)
    if blocked:
        if layout.replication != 1:
            raise ValueError("blocked test expects unreplicated input")
        out_row, token = t % n, (t // n) % batch
        source = out_row * batch + token
    else:
        token = t % batch
        out_row = (t // batch) % n
        source = ((t // (batch * layout.replication)) % n) * batch + token
    interpret = Prepared(graph, Symbolic())
    for start in range(0, n * batch, chunk):
        columns = np.arange(start, min(start + chunk, n * batch))
        basis = (source[:, None] == columns).astype(int).astype(object)
        active = token[:, None] == columns % batch
        best = None
        for projection, actual in enumerate(interpret(basis)):
            expected = np.where(active, w[projection, out_row[:, None], columns // batch], 0)
            mismatch = (actual != expected).T
            if mismatch.any():
                col, slot = map(int, np.unravel_index(mismatch.argmax(), mismatch.shape))
                j = int(columns[col])
                if best is None or j < best.feature * batch + best.token:
                    best = Counterexample(j // batch, j % batch, projection, slot,
                                          expected[slot, col], actual[slot, col])
        if best is not None:
            return best
    return None
