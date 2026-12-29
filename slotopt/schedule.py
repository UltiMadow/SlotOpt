"""Replication, input conversion and analytical scheduling for dense projections."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .compiler import Layout, lower_projections, share_rotations
from .ir import Builder


@dataclass(frozen=True, order=True)
class Case:
    r: int
    b: int
    share: bool = True
    fixed: bool = False


@lru_cache(maxsize=128)
def conversion_shifts(n, r):
    # For destination feature position j take source floor(j/r) mod n.
    return tuple(sorted({(j // r - j) % n for j in range(n * r)}))


def replicate_input(builder, layout):
    """Translate a tiled, token-interleaved input to layout using one mask layer."""
    n, batch, r = layout.n, layout.batch, layout.replication
    if r == 1:
        return builder.x
    j = np.arange(layout.slots) // batch
    required = (j // r - j) % n
    y = None
    for shift in conversion_shifts(n, r):
        part = builder.mul(builder.rotate(builder.x, shift * batch),
                           (required == shift).astype(int), mask=True)
        y = part if y is None else builder.add(y, part)
    return y


def compile_case(w, layout, case):
    if layout.replication != case.r:
        raise ValueError("case and layout must use the same replication")
    builder = Builder(layout.slots)
    x = replicate_input(builder, layout) if case.fixed else builder.x
    outputs = lower_projections(builder, x, w, layout, case.b)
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

    @property
    def depth(self):
        return 1 + int(self.masks > 0)

    @property
    def rotations(self):
        return self.early + self.late + self.gather_rotations

    def score(self, costs, model="full"):
        if model == "rotations":
            return self.rotations
        if model not in ("full", "ignore_conversion"):
            raise ValueError("unknown scheduling model")
        use_gather = bool(self.masks and model == "full")
        level = int(use_gather)
        score = (self.early * costs[f"rot{level}"]
                 + self.products * costs[f"mul{level}"]
                 + self.late * costs[f"rot{level+1}"]
                 + self.additions * costs[f"add{level+1}"])
        if use_gather:
            score += (self.gather_rotations * costs["rot0"] + self.masks * costs["mul0"]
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
    shifts = {k*r for k in small} | {k*r for k in large} | set(folds)
    gather = conversion_shifts(n, r) if case.fixed and r != 1 else ()
    shifts.update(k for k in gather if k)
    return Estimate(len(small) * (1 if case.share else projections),
                    projections * (len(large) + len(folds)),
                    projections * terms, projections * (terms-1 + len(folds)),
                    len(gather), sum(k != 0 for k in gather),
                    tuple(sorted(k*batch for k in shifts)))


def candidates(n, batch, slots, *, fixed=False):
    """List all shared schedules in this template. r=1 needs no conversion."""
    Layout(n, batch, slots)
    r = 1
    while n % r == 0 and slots % (n*batch*r) == 0:
        for b in range(1, n//r+1):
            yield Case(r, b, fixed=fixed and r > 1)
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
