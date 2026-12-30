"""Context-aware pricing for fixed-topology, single-ciphertext DAGs.

One profile represents one backend configuration. All costs are integer ns.
The optimizer is untrusted. Rebind the source, target and witness before execution.
"""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json

from ..bridge import VerifiedPlan
from ..chain_search import Context, Infeasible
from ..dag import DAG, Plan
from ..dag_lowering import recount


def digest(obj):
    blob = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()+b"\n"
    return sha256(blob).hexdigest()


def _int(x, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError("expected integral cost, dimension or constraint")
    return x


def check_profile(p):
    depth = _int(p["depth"], 1)
    width = _int(p["slots"], 1)
    ring = _int(p["ring"], 2)
    Context(width, depth, tuple(p["scales"]), p["mode"])
    if (p["unit"] != "ns" or p["scaling_mod_bits"] != 50 or width & (width-1)
            or ring & (ring-1) or width > ring//2 or len(p["prices"]) != depth+1):
        raise ValueError("incompatible profile")
    for level, row in enumerate(p["prices"]):
        names = {"rotate","prep","fast","add"}
        if level < depth:
            names.update(("mul","square"))
        if set(row) != names:
            raise ValueError("missing or extra primitive")
        for v in row.values():
            _int(v)
    expected = {f"{a},{b}" for a in range(depth+1) for b in range(depth+1) if a != b}
    if set(p["mixed"]) != expected:
        raise ValueError("incomplete mixed-level prices")
    for v in p["mixed"].values():
        _int(v)
    for field in ("context","square_key","rotation_key","encode"):
        _int(p["setup"][field])


def compatible(profiles, slots):
    """One calibrated depth per configuration, all from the same backend."""
    by_depth = {}
    for p in profiles:
        if p["slots"] != slots:
            continue
        check_profile(p)
        if p["depth"] in by_depth:
            raise ValueError("duplicate context")
        by_depth[p["depth"]] = p
    if not by_depth:
        raise Infeasible("no calibrated context at this width")
    if len({p["openfhe"] for p in by_depth.values()}) != 1:
        raise ValueError("calibrations span multiple backend versions")
    return [by_depth[d] for d in sorted(by_depth)]


@dataclass(frozen=True)
class Price:
    depth: int
    online_ns: int
    setup_ns: int
    calls: int

    @property
    def total_ns(self):
        return self.calls*self.online_ns+self.setup_ns


def preparation(p, offsets, square, constants):
    costs = p["setup"]
    return (costs["context"]+len(offsets)*costs["rotation_key"]
            +int(bool(square))*costs["square_key"]+constants*costs["encode"])


def price(plan, profile, calls, *, cold=True, reserve=0, key_cap=None):
    if type(plan) is not VerifiedPlan:
        raise TypeError("bind the program before pricing it")
    _int(calls, 1)
    _int(reserve)
    check_profile(profile)
    g = plan.graph
    c = g.counts()
    if g.width != profile["slots"] or c.depth+reserve > profile["depth"]:
        raise Infeasible("insufficient context")
    if key_cap is not None and len(c.offsets) > _int(key_cap):
        raise Infeasible("rotation key budget exceeded")
    cost = recount(g, profile["prices"], profile["mixed"])
    setup = preparation(profile, c.offsets, c.squares, c.masks+c.products) if cold else 0
    return Price(profile["depth"], cost, setup, calls)


@dataclass(frozen=True)
class Deployment:
    plan: VerifiedPlan
    cost: Price
    path: str
    profile_id: str


def select_pool(candidates, profiles, calls, *, expected_source, cold=True,
                key_cap=None, reserve=0):
    """Score verified alternatives including an original fallback under one contract."""
    candidates = tuple(candidates)
    if not candidates or any(type(p) is not VerifiedPlan or p.source_id != expected_source
                             for p in candidates):
        raise ValueError("expected verified alternatives with one trusted source")
    options = []
    for p in compatible(profiles, candidates[0].graph.width):
        for index, plan in enumerate(candidates):
            try:
                cost = price(plan, p, calls, cold=cold, reserve=reserve, key_cap=key_cap)
            except Infeasible:
                continue
            options.append(Deployment(plan, cost, f"alternative-{index}", digest(p)))
    if not options:
        raise Infeasible("no deployable candidate")
    return min(options, key=lambda o:o.cost.total_ns)


def weighted(profile, calls, cold):
    """Fold R uses and encoding into additive costs. Handle shared keys at termination."""
    _int(calls, 1)
    copy = deepcopy(profile)
    for row in copy["prices"]:
        for op in row:
            row[op] *= calls
            if cold and op == "mul":
                row[op] += profile["setup"]["encode"]
    copy["mixed"] = {k:calls*v for k,v in profile["mixed"].items()}
    return copy


@dataclass(frozen=True)
class Candidate:
    dag: DAG
    path: Plan
    profile: dict
    calls: int
    cold: bool
    score: int
    visits: int
    peak: int

    def materialize(self, *, expected_source, budget=60_000_000):
        case = self.dag.export(self.path)
        plan = VerifiedPlan.from_case(case, expected_source=expected_source, budget=budget)
        actual = price(plan, self.profile, self.calls, cold=self.cold,
                       reserve=self.profile["depth"]-self.dag.max_level, key_cap=self.dag.key_cap)
        levels = plan.graph.depths()
        if (actual.total_ns != self.score or frozenset(plan.graph.counts().offsets) != self.path.offsets
                or tuple(levels[r] for r in (0,*plan.ends)) != self.path.levels):
            raise ValueError("physical program disagrees with the planning ledger")
        return Deployment(plan, actual, self.path.label(), digest(self.profile)), case


def frontier(dag, profile, calls, cold, *, canonical=False, exhaustive=False):
    """Exact over this finite DAG family and objective, at one fixed context."""
    square = any(isinstance(node[0], str) and node[0] == "square" for node in dag.nodes)
    visits = [0]
    peak = 1
    keep_keys = dag.key_cap is not None or (cold and profile["setup"]["rotation_key"] > 0)

    def score(plan):
        return plan.score+(preparation(profile, plan.offsets, square, 0) if cold else 0)

    if exhaustive:
        if canonical:
            raise ValueError("exhaustive is for the full family")
        def visit(plan):
            if len(plan.choices) == len(dag.nodes):
                yield plan
            else:
                for child in dag.successors(plan, visits):
                    yield from visit(child)
        complete = visit(dag.initial)
    else:
        layer = (dag.initial,)
        for _ in dag.nodes:
            new = {}
            for plan in layer:
                for child in dag.successors(plan, visits, canonical):
                    key = (child.live, child.offsets if keep_keys else None)
                    if key not in new or child.score < new[key].score:
                        new[key] = child
            layer = new.values()
            peak = max(peak, len(new))
        complete = layer
    best = min(complete, key=score, default=None)
    if best is None:
        raise Infeasible("no feasible complete path")
    return Candidate(dag, best, profile, calls, cold, score(best), visits[0], peak)


def optimize(source, profiles, *, calls, widths, cold=True, reserve=0, key_cap=None,
             limit=1_000_000, canonical=False, exhaustive=False, shallowest=False):
    """Return an untrusted candidate. Call materialize before any deployment.

    Use a singleton profile for a fixed context. cold=False optimizes only
    online time, assuming all preparation is paid and keys are available.
    """
    _int(reserve)
    _int(calls, 1)
    widths = tuple(widths)
    choices = []
    for p in compatible(profiles, len(source["input"])):
        if reserve > p["depth"]:
            continue
        dag = DAG(source, weighted(p, calls, cold), widths=widths,
                  reserve=reserve, key_cap=key_cap, limit=limit)
        try:
            option = frontier(dag, p, calls, cold, canonical=canonical, exhaustive=exhaustive)
        except Infeasible:
            continue
        if shallowest:
            return option
        choices.append(option)
    if not choices:
        raise Infeasible("no deployable DAG in this profile set")
    return min(choices, key=lambda c:c.score)
