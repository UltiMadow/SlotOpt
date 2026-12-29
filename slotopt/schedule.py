"""Replication, input conversion and analytical scheduling for dense projections."""

from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

import numpy as np

from .compiler import Layout, lower_projections, share_rotations
from .ir import Builder


@dataclass(frozen=True, order=True)
class Case:
    r: int
    b: int
    share: bool = True
    fixed: bool = False
    gather_width: int = 0  # 0 keeps the direct gather used in the original study.
    shifted: bool = False

    def __post_init__(self):
        if type(self.gather_width) is not int or self.gather_width < 0:
            raise ValueError("gather width must be a nonnegative integer")
        if (self.gather_width or self.shifted) and (not self.fixed or self.r == 1):
            raise ValueError("this plan requires an encrypted layout conversion")


@lru_cache(maxsize=128)
def conversion_shifts(n, r):
    # For destination feature position j take source floor(j/r) mod n.
    return tuple(sorted({(j // r - j) % n for j in range(n * r)}))


def replicate_input(builder, layout, gather_width=0, *, shifted=False):
    """Translate a tiled, token-interleaved input to layout using one mask layer."""
    n, batch, r = layout.n, layout.batch, layout.replication
    count, stride = (r, batch*(n//r)) if shifted else (n, batch)
    if type(gather_width) is not int or not 0 <= gather_width <= count or (gather_width and r == 1):
        raise ValueError("invalid gather width")
    if builder.width != layout.slots:
        raise ValueError("layout does not fit graph")
    if r == 1:
        return builder.x
    j = np.arange(layout.slots) // batch
    required = (j // n) % r if shifted else (j // r - j) % n
    y = None
    if gather_width:
        small = [builder.rotate(builder.x, i * stride) for i in range(gather_width)]
        for s in range(0, count, gather_width):
            part = None
            for k in range(s, min(s + gather_width, count)):
                mask = np.roll((required == k).astype(int), s * stride)
                term = builder.mul(small[k - s], mask, mask=True)
                part = term if part is None else builder.add(part, term)
            group = builder.rotate(part, s * stride)
            y = group if y is None else builder.add(y, group)
        return y
    for shift in (range(r) if shifted else conversion_shifts(n, r)):
        part = builder.mul(builder.rotate(builder.x, shift * stride),
                           (required == shift).astype(int), mask=True)
        y = part if y is None else builder.add(y, part)
    return y


def compile_case(w, layout, case):
    if layout.replication != case.r:
        raise ValueError("case and layout must use the same replication")
    builder = Builder(layout.slots)
    x = (replicate_input(builder, layout, case.gather_width, shifted=case.shifted)
         if case.fixed else builder.x)
    outputs = lower_projections(builder, x, w, layout, case.b, shifted=case.shifted)
    graph = builder.finish(*outputs)
    return share_rotations(graph) if case.share else graph


@dataclass(frozen=True)
class Estimate:
    early: int
    late: int
    products: int
    additions: int
    masks: int
    gather_rotations: int
    offsets: tuple[int, ...]
    gather_outer: int = 0

    @property
    def depth(self):
        return 1 + int(self.masks > 0)

    @property
    def rotations(self):
        return self.early + self.late + self.gather_rotations

    def score(self, costs, model="full"):
        if model == "rotations":
            return self.rotations
        if model not in ("full", "ignore_conversion", "hoisted"):
            raise ValueError("unknown scheduling model")
        def same_source(count, depth):
            if model == "hoisted" and count > 1:
                return costs[f"prep{depth}"] + count * costs[f"fast{depth}"]
            return count * costs[f"rot{depth}"]

        use_gather = bool(self.masks and model != "ignore_conversion")
        level = int(use_gather)
        score = (same_source(self.early, level)
                 + self.products * costs[f"mul{level}"]
                 + self.late * costs[f"rot{level+1}"]
                 + self.additions * costs[f"add{level+1}"])
        if use_gather:
            score += (same_source(self.gather_rotations - self.gather_outer, 0)
                      + self.gather_outer * costs["rot1"] + self.masks * costs["mul0"]
                      + (self.masks - 1) * costs["add1"])
        return score


def estimate(n, batch, slots, case, projections=3):
    """Counts exclude zero rotations. Core additions and gather additions are separate."""
    b, r = case.b, case.r
    Layout(n, batch, slots, r)
    terms = n // r
    if not 1 <= b <= terms or projections < 1:
        raise ValueError("invalid grouping or number of projections")
    small = range(1, b)
    large = range(b, terms, b)
    folds = [n << i for i in range(r.bit_length() - 1)]
    step = 1 if case.shifted else r
    shifts = {k*step for k in small} | {k*step for k in large} | set(folds)
    gather = range(r) if case.shifted else (conversion_shifts(n, r) if case.fixed and r != 1 else ())
    stride = terms if case.shifted else 1
    g = case.gather_width
    if g > len(gather):
        raise ValueError("gather width exceeds the number of masks")
    inner = range(1, g) if g else tuple(k for k in gather if k)
    outer = range(g, len(gather), g) if g else ()
    shifts.update(i * stride for i in inner)
    shifts.update(i * stride for i in outer)
    return Estimate(len(small) * (1 if case.share else projections),
                    projections * (len(large) + len(folds)),
                    projections * terms, projections * (terms-1 + len(folds)),
                    len(gather), len(inner) + len(outer),
                    tuple(sorted(k*batch for k in shifts)), len(outer))


def candidates(n, batch, slots, *, fixed=False, gather_width=0, shifted=False):
    """List all shared schedules in this template. r=1 needs no conversion."""
    Layout(n, batch, slots)
    if (type(gather_width) is not int or not 0 <= gather_width <= n
            or ((gather_width or shifted) and not fixed)):
        raise ValueError("use a gather width in [1, n] with a fixed input")
    r = 1
    while n % r == 0 and slots % (n*batch*r) == 0:
        for b in range(1, n//r+1):
            yield Case(r, b, fixed=fixed and r > 1)
            if gather_width and r > 1:
                yield Case(r, b, fixed=True, gather_width=gather_width)
            if shifted and r > 1:
                yield Case(r, b, fixed=True, shifted=True)
                if r >= 4:
                    yield Case(r, b, fixed=True, gather_width=isqrt(r), shifted=True)
        r *= 2


def choose(plans, estimates, costs, *, model="full", max_offsets=None, max_depth=None):
    """Tie-break by distinct key offsets and then lexicographic schedule."""
    def key(p):
        stats = estimates[p]
        return stats.score(costs, model), len(stats.offsets), p
    feasible = [p for p in plans if
                (max_offsets is None or len(estimates[p].offsets) <= max_offsets) and
                (max_depth is None or estimates[p].depth <= max_depth)]
    if not feasible:
        raise ValueError("no feasible plan under these constraints")
    return min(feasible, key=key)
