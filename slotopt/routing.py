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
    rotations, disjoint addition and binary masks. Sums, rotations and binary
    masks can then route products. The layout specifies the packed input boundary.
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
    output_masks = {}
    weighted = [False]
    for reg, op in enumerate(graph.ops, 1):
        if op.kind == "square":
            raise ValueError("linear routing cannot verify square, use slotopt.replay")
        a = op.args[0]
        after_product = weighted[a]
        if op.kind == "mul":
            if after_product:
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
            after_product = True
        elif op.kind == "mask":
            mask = np.asarray(op.weights, dtype=bool)
            if after_product:
                output_masks[reg] = mask
            else:
                sources[reg] = np.where(mask, sources[a], -1)
        elif op.kind == "rotate":
            if not after_product:
                sources[reg] = sources[a][(pos + op.shift) % slots]
        elif op.kind == "add":
            b = op.args[1]
            if after_product != weighted[b]:
                raise ValueError("mixed weighted and unweighted addition")
            if not after_product:
                x, y = sources[a], sources[b]
                if np.any((x >= 0) & (y >= 0)):
                    raise ValueError("overlapping sources before a product are unsupported")
                sources[reg] = np.maximum(x, y)
        weighted.append(after_product)

    output_row = (pos // batch) % n
    # Keep original output indices even when a mask drops part of a path.
    visits = 0
    for proj, out in enumerate(graph.outputs):
        if not weighted[out]:
            raise RouteError(f"projection {proj}: unweighted output")
        seen = np.zeros((slots, n), dtype=bool)
        stack = [(out, 0, pos)]
        while stack:
            reg, shift, active = stack.pop()
            visits += active.size
            if visits > budget:
                raise ValueError("route check exceeds the path work budget")
            op = graph.ops[reg-1]
            if op.kind == "add":
                stack.extend((arg, shift, active) for arg in op.args)
            elif op.kind == "rotate":
                stack.append((op.args[0], (shift + op.shift) % slots, active))
            elif op.kind == "mask":
                keep = output_masks[reg][(active + shift) % slots]
                if keep.any():
                    stack.append((op.args[0], shift, active[keep]))
            else:
                src, tags = products[reg]
                indices = (active + shift) % slots
                identity = src[indices]
                col = identity // batch
                expected = (proj*n + output_row[active])*n + col
                for reason, invalid in (
                    ("missing input", identity < 0),
                    ("wrong token", identity % batch != lane[active]),
                    ("wrong weight label", tags[indices] != expected),
                    ("duplicate feature", seen[active, col]),
                ):
                    if invalid.any():
                        t = int(active[invalid.argmax()])
                        raise RouteError(f"projection {proj}, slot {t}, register {reg}: {reason}")
                seen[active, col] = True
        if not seen.all():
            t, j = divmod(int(seen.argmin()), n)
            raise RouteError(f"projection {proj}, slot {t}: missing feature {j}, expected exactly {n}")
    return Coverage(slots, m, m*slots*n, slots*len(products), values is not None)
