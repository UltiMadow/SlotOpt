"""Finite-state, additive chain search. No compiler or OpenFHE imports."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Context:
    slots: int
    depth: int
    scales: tuple[float, ...]
    mode: str = "FLEXIBLEAUTOEXT"

    def __post_init__(self):
        if (self.slots < 1 or self.depth < 1 or self.mode != "FLEXIBLEAUTOEXT"
                or len(self.scales) != self.depth+1
                or any(not isfinite(s) or s <= 0 for s in self.scales)):
            raise ValueError("unsupported context profile")


@dataclass(frozen=True)
class State:
    layout: str
    context: Context
    level: int
    # Only part of the merge key when a finite rotation-key cap is active.
    keys: frozenset[int] = frozenset()

    @property
    def scale(self):
        return self.context.scales[self.level]


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kernel: str
    via: str
    baby: int
    depth: int
    offsets: frozenset[int]
    # (relative input level, primitive, count), masks priced as mul
    charges: tuple[tuple[int, str, int], ...]
    active: tuple[int, ...] = ()

    def price(self, prices, level):
        return sum(prices[level+step][kind]*amount for step, kind, amount in self.charges)

    def label(self):
        via = f"/via-{self.via}" if self.via != self.src else ""
        return f"{self.src}>{self.dst}/{self.kernel}{via}/{self.baby}"


@dataclass(frozen=True)
class Path:
    score: int
    edges: tuple[Edge, ...]
    states: tuple[State, ...]

    @property
    def offsets(self):
        return frozenset().union(*(e.offsets for e in self.edges))

    def label(self):
        return " | ".join(edge.label() for edge in self.edges)


class Infeasible(ValueError):
    pass


class ChainSearch:
    """Minimize total predicted cost for a fixed source and backend context."""

    def __init__(self, stages, profile, *, start="periodic", end="periodic",
                 reserve=0, key_cap=None, limit=1_000_000):
        self.stages = tuple(tuple(stage) for stage in stages)
        self.context = Context(profile["slots"], profile["depth"], tuple(profile["scales"]),
                               profile["mode"])
        self.prices = tuple(dict(row) for row in profile["prices"])
        if (len(self.prices) != self.context.depth+1
                or any(type(v) is not int or v < 0 for row in self.prices for v in row.values())):
            raise ValueError("expected nonnegative integer prices by level")
        if (type(reserve) is not int or not 0 <= reserve <= self.context.depth
                or (key_cap is not None and (type(key_cap) is not int or key_cap < 0))
                or type(limit) is not int or limit < 1):
            raise ValueError("invalid resource limit")
        self.end, self.key_cap, self.limit = end, key_cap, limit
        self.max_level = self.context.depth-reserve
        self.initial = Path(0, (), (State(start, self.context, 0),))

    def extend(self, path, edge):
        p = path.states[-1]
        level = p.level+edge.depth
        if p.layout != edge.src or level > self.max_level:
            return None
        keys = frozenset()
        if self.key_cap is not None:
            keys = p.keys | edge.offsets
            if len(keys) > self.key_cap:
                return None
        state = State(edge.dst, self.context, level, keys)
        return Path(path.score+edge.price(self.prices, p.level),
                    path.edges+(edge,), path.states+(state,))

    def solve(self, *, policy="dp", allowed=None):
        """Greedy takes the cheapest extendible first step, ignoring suffix price."""
        if policy not in ("dp", "greedy"):
            raise ValueError("expected dp or greedy")
        visits = 0

        def successors(i, path):
            nonlocal visits
            for edge in self.stages[i]:
                if edge.src != path.states[-1].layout or (allowed and not allowed(i, edge)):
                    continue
                visits += 1
                if visits > self.limit:
                    raise RuntimeError("chain search transition budget exhausted")
                candidate = self.extend(path, edge)
                if candidate is not None:
                    yield candidate

        if policy == "greedy":
            dead = set()

            def walk(i, path):
                state = path.states[-1]
                if i == len(self.stages):
                    return path if state.layout == self.end else None
                if (i, state) not in dead:
                    for candidate in sorted(successors(i, path), key=lambda p: p.score):
                        result = walk(i+1, candidate)
                        if result is not None:
                            return result
                    dead.add((i, state))
                return None

            answer = walk(0, self.initial)
            if answer is None:
                raise Infeasible("no complete greedy path")
            return answer

        frontier = {self.initial.states[0]: self.initial}
        for i in range(len(self.stages)):
            next_layer = {}
            for path in frontier.values():
                for candidate in successors(i, path):
                    state = candidate.states[-1]
                    if state not in next_layer or candidate.score < next_layer[state].score:
                        next_layer[state] = candidate
            frontier = next_layer
        finals = [p for s, p in frontier.items() if s.layout == self.end]
        if not finals:
            raise Infeasible("no complete path under the requested constraints")
        return min(finals, key=lambda p: p.score)

    def enumerate_paths(self):
        """Independent exhaustive traversal. No state merging or DP transition helper."""
        visits = 0

        def walk(i, name, level, keys, score, edges, states):
            nonlocal visits
            if i == len(self.stages):
                if name == self.end:
                    yield Path(score, edges, states)
                return
            for e in self.stages[i]:
                if e.src != name:
                    continue
                visits += 1
                if visits > self.limit:
                    raise RuntimeError("exhaustive transition budget exhausted")
                new_level, union = level+e.depth, keys.union(e.offsets)
                if new_level > self.max_level or (self.key_cap is not None and len(union) > self.key_cap):
                    continue
                cost = sum(num*self.prices[level+delta][op] for delta, op, num in e.charges)
                state = State(e.dst, self.context, new_level,
                              union if self.key_cap is not None else frozenset())
                yield from walk(i+1, e.dst, new_level, union, score+cost, edges+(e,), states+(state,))

        yield from walk(0, self.initial.states[0].layout, 0, frozenset(), 0, (), self.initial.states)

    def exhaustive(self):
        best = min(self.enumerate_paths(), key=lambda p: p.score, default=None)
        if best is None:
            raise Infeasible("exhaustive search found no complete path")
        return best
