"""Check labelled dense linear maps, independently of both numeric executors."""

from dataclasses import dataclass

import numpy as np


DEFAULT_BUDGET = 16_777_216


class RouteError(ValueError):
    """A routing requirement or concrete weight substitution failed."""


@dataclass(frozen=True)
class Coverage:
    slots: int
    projections: int
    terms: int
    weight_entries: int
    substitutions_checked: bool


def weight_labels(n, projections=3):
    """One-based IDs for independent symbols W[projection, row, column]."""
    return np.arange(1, projections*n*n + 1, dtype=np.int64).reshape(projections, n, n)


def _check_structure(labelled, concrete, weights, n):
    if (labelled.width != concrete.width or labelled.outputs != concrete.outputs
            or len(labelled.ops) != len(concrete.ops)):
        raise RouteError("different graph shape or outputs")
    w = np.asarray(weights)
    if w.shape != (len(labelled.outputs), n, n) or w.dtype.kind not in "iuf":
        raise ValueError("expected one numeric n by n matrix per output")
    for reg, (a, b) in enumerate(zip(labelled.ops, concrete.ops, strict=True), 1):
        if (a.kind, a.args, a.shift) != (b.kind, b.args, b.shift):
            raise RouteError(f"register {reg}: operation or operands changed")
        if a.kind == "mask" and a.weights != b.weights:
            raise RouteError(f"register {reg}: mask changed")
    return w.ravel()


def verify_routes(graph, layout, *, concrete=None, weights=None, budget=DEFAULT_BUDGET):
    """Validate a graph compiled using weight_labels, with optional exact substitution.

    Before each labelled product, a slot must route at most one input via
    rotations, disjoint addition and binary masks. After it, only sums and
    rotations are supported. The layout specifies the packed input boundary.
    """
    n, batch, slots = layout.n, layout.batch, layout.slots
    m = len(graph.outputs)
    if slots != graph.width or (concrete is None) != (weights is None):
        raise ValueError("incompatible width or incomplete concrete check")
    if slots * (len(graph.ops) + m*n) > budget:
        raise ValueError("route check exceeds the slot work budget")
    values = None if concrete is None else _check_structure(graph, concrete, weights, n)
    pos = np.arange(slots, dtype=np.int64)
    lane = pos % batch
    # Input identity is feature * batch + token. A masked-out slot uses -1.
    sources = {0: (pos // (batch * layout.replication) % n)*batch + lane}
    products = {}
    # Zero denotes a pre-product value. Saturation bounds malformed DAGs.
    paths = [0]
    for reg, op in enumerate(graph.ops, 1):
        a = op.args[0]
        count = paths[a]
        if op.kind == "mul":
            if count:
                raise ValueError("nested weight products are unsupported")
            tags = np.asarray(op.weights)
            if tags.dtype.kind not in "iu" or tags.min() < 1 or tags.max() > m*n*n:
                raise ValueError("expected a valid integer weight label in each slot")
            tags = tags.astype(np.int64, copy=False) - 1
            if values is not None:
                actual = np.asarray(concrete.ops[reg-1].weights)
                if actual.dtype != values.dtype or not np.array_equal(actual, values[tags]):
                    raise RouteError(f"register {reg}: incorrect weight substitution")
            products[reg] = (sources[a], tags)
            count = 1
        elif op.kind == "mask":
            if count:
                raise ValueError("masks after a labelled product are unsupported")
            sources[reg] = np.where(np.asarray(op.weights, dtype=bool), sources[a], -1)
        elif op.kind == "rotate":
            if not count:
                sources[reg] = sources[a][(pos + op.shift) % slots]
        elif op.kind == "add":
            b = op.args[1]
            if bool(count) != bool(paths[b]):
                raise ValueError("mixed weighted and unweighted addition")
            if count:
                count = min(n+1, count + paths[b])
            else:
                x, y = sources[a], sources[b]
                if np.any((x >= 0) & (y >= 0)):
                    raise ValueError("overlapping sources before a product are unsupported")
                sources[reg] = np.maximum(x, y)
        paths.append(count)

    output_row = (pos // batch) % n
    # Expand output paths iteratively. Each leaf covers every slot at once.
    visits = 0
    for proj, out in enumerate(graph.outputs):
        if paths[out] != n:
            raise RouteError(f"projection {proj}: expected exactly {n} product paths")
        seen = np.zeros((slots, n), dtype=bool)
        stack = [(out, 0)]
        while stack:
            visits += 1
            if visits > budget:
                raise ValueError("route check exceeds the path work budget")
            reg, shift = stack.pop()
            op = graph.ops[reg-1]
            if op.kind == "add":
                stack.extend((arg, shift) for arg in op.args)
            elif op.kind == "rotate":
                stack.append((op.args[0], (shift + op.shift) % slots))
            else:
                src, tags = products[reg]
                indices = (pos + shift) % slots
                identity = src[indices]
                col = identity // batch
                expected = (proj*n + output_row)*n + col
                for reason, invalid in (
                    ("missing input", identity < 0),
                    ("wrong token", identity % batch != lane),
                    ("wrong weight label", tags[indices] != expected),
                    ("duplicate feature", seen[pos, col]),
                ):
                    if invalid.any():
                        t = int(invalid.argmax())
                        raise RouteError(f"projection {proj}, slot {t}, register {reg}: {reason}")
                seen[pos, col] = True
        # n distinct columns in [0,n) imply full coverage.
    return Coverage(slots, m, m*slots*n, slots*len(products), values is not None)
