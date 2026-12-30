"""Bounded sum rewrites. The independent validator is the admission boundary."""

from copy import deepcopy
from dataclasses import dataclass, replace

from .bridge import VerifiedPlan
from .demand import slot_demand
from .ir import Program
from .partial_sums import ProbeBudget, propose
from .validation import DEFAULT_BUDGET, validate


def document(graph):
    tape = []
    for op in graph.ops:
        row = [op.kind, *op.args]
        if op.kind == "rotate":
            row.append(op.shift)
        elif op.kind in ("mul", "mask"):
            row.append(list(op.weights))
        tape.append(row)
    return dict(version=1, width=graph.width, ops=tape, outputs=list(graph.outputs))


def cost(graph):
    c = graph.counts()
    return (c.products+c.masks, c.rotations, c.depth, c.additions, c.squares, len(c.offsets))


def dominates(x, y):
    return x != y and all(a <= b for a, b in zip(x, y, strict=True))


@dataclass(frozen=True)
class Candidate:
    case: tuple
    plan: VerifiedPlan
    origin: tuple
    edits: tuple = ()

    @property
    def cost(self):
        return cost(self.plan.graph)


@dataclass
class Search:
    pools: dict
    winners: dict
    failures: list
    probes: ProbeBudget
    truncated: bool


def choose(pool, base):
    """Ties favor the earlier proposal. Never trade a regression for a saving."""
    return min((c for c in pool if c is base or dominates(c.cost, base.cost)),
               key=lambda c: c.cost, default=base)


def structural_zeros(g, layout):
    z = [{i for i, k in enumerate(layout) if k == "zero"}]
    for op in g.ops:
        zeros = z[op.args[0]]
        if op.kind == "rotate":
            zeros = {(i-op.shift) % g.width for i in zeros}
        elif op.kind == "add":
            zeros = zeros & z[op.args[1]]
        elif op.kind in ("mask", "mul"):
            zeros = zeros | {i for i, x in enumerate(op.weights) if x == 0}
        z.append(zeros)
    return z


def absorb(g, reg, holes):
    """Move a clearing mask through pointwise ops and aligned additions.

    Stop on each path at a plaintext operand. Never cross a public boundary.
    """
    pending, changes = {reg: holes}, {}
    for r, op in enumerate(g.ops[reg:], reg+1):
        if not any(a in pending for a in op.args):
            continue
        z = pending.get(op.args[0])
        if op.kind == "add":
            if z is None or z != pending.get(op.args[1]):
                return None
            pending[r] = z
        elif op.kind == "rotate":
            pending[r] = {(i-op.shift) % g.width for i in z}
        elif op.kind == "square":
            pending[r] = z
        else:
            changes[r] = tuple(0 if i in z else v for i, v in enumerate(op.weights))
    return None if any(o in pending for o in g.outputs) else changes


def products(g, end, parent):
    """The checker's tag order is ascending register order in this slice."""
    seen, todo = set(), [end]
    while todo:
        r = todo.pop()
        if r == parent or r in seen:
            continue
        seen.add(r)
        todo.extend(g.ops[r-1].args)
    return sorted(r for r in seen if g.ops[r-1].kind == "mul")


def affected(graph, reg, changes):
    """Track potentially invalidated zero promises through later boundaries."""
    dirty = {reg: {i for i, w in enumerate(graph.ops[reg-1].weights) if not w}}
    for r, op in enumerate(graph.ops[reg:], reg+1):
        slots = set().union(*(dirty.get(a, ()) for a in op.args))
        if op.kind == "rotate":
            slots = {(i-op.shift) % graph.width for i in slots}
        elif op.kind in ("mask", "mul"):
            weights = changes.get(r, op.weights)
            slots = {i for i in slots if weights[i] != 0}
        if slots:
            dirty[r] = slots
    return dirty


def bypass(candidate, reg, mode, changes):
    """Regenerate all affected references, contracts and constant labels."""
    src, _, witness = candidate.case
    graph = candidate.plan.graph
    predecessor, = graph.ops[reg-1].args

    def ref(r):
        return predecessor if r == reg else r - int(r > reg)

    ops = tuple(replace(op, args=tuple(map(ref, op.args)), weights=changes.get(r, op.weights))
                for r, op in enumerate(graph.ops, 1) if r != reg)
    new = Program(graph.width, ops, tuple(map(ref, graph.outputs)))
    proof = deepcopy(witness)
    dirty = {} if mode == "zero" else affected(graph, reg, changes)
    ends = (0, *candidate.plan.ends)
    for node, b in zip(src["nodes"], proof["blocks"], strict=True):
        old = b["end"]
        if changes and b["tags"]:
            ids = products(graph, old, ends[node["args"][0]])
            for r, tags in zip(ids, b["tags"], strict=True):
                if r in changes:
                    for i, value in enumerate(changes[r]):
                        if value == 0:
                            tags[i] = 0
        b["end"] = ref(old)
        if old not in graph.outputs:
            for i in dirty.get(old, ()):
                if b["slots"][i] == "zero":
                    b["slots"][i] = "any"
    return src, document(new), proof


def attempts(candidate, policy, coarse):
    g = candidate.plan.graph
    need = slot_demand(g)
    zeros = structural_zeros(g, candidate.plan.inputs)
    for r, op in enumerate(g.ops, 1):
        if op.kind != "mask":
            continue
        holes = {i for i, w in enumerate(op.weights) if w == 0}
        if holes <= zeros[op.args[0]]:
            yield r, "zero", {}
            continue
        if policy in ("A", "J") and not coarse and holes.isdisjoint(need[r]):
            yield r, "demand", {}
        if policy in ("F", "J"):
            changed = absorb(g, r, holes)
            if changed is not None:
                yield r, "fold", changed


def search(case, *, structures=32, probes=65536, work=DEFAULT_BUDGET, reuse="semantic",
           coarse=False):
    """Keep the source fixed. Validate after each single change, including renaming.

    S, Z, A, F, J share a proposal pool. P applies J to only the strict winner.
    'structures' includes the original. A failed seed cannot be a fallback.
    """
    if any(type(k) is not int or k < 1 for k in (structures, probes, work)):
        raise ValueError("positive integer budgets required")
    if reuse not in ("semantic", "tree", "none"):
        raise ValueError("unknown sharing policy")
    src, target, proof = deepcopy(case)
    initial = VerifiedPlan.from_case((src, target, proof), budget=work)
    if proof["version"] != 3:
        raise ValueError("reduction search requires v3 evidence")
    base = Candidate((src, target, proof), initial, ("input",))
    failures, strict = [], [base]
    bound = ProbeBudget(probes)
    seen = {initial.graph}
    truncated = False

    def admit(triple, origin, edits):
        # Keep diagnostic status even if the typed execution bridge cannot bind.
        try:
            plan = VerifiedPlan.from_case(triple, budget=work, expected_source=initial.source_id)
        except ValueError as e:
            v = validate(*triple, budget=work)
            failures.append(dict(origin=origin, edits=edits, detail=str(e),
                                 status="UNBOUND" if v.status == "ACCEPT" else v.status,
                                 work=v.work))
            return None
        return Candidate(triple, plan, origin, edits)

    for kind, reg, shifts, g in propose(src, proof, initial.graph, bound, reuse=reuse):
        if g in seen:
            continue
        if len(seen) >= structures:
            truncated = True
            break
        seen.add(g)
        w = deepcopy(proof)
        w["blocks"][-1]["end"] = len(g.ops)
        entry = admit((src, document(g), w), (kind, reg, shifts), ())
        if entry:
            strict.append(entry)

    def rewrite(c, policy):
        while True:
            for r, mode, changes in attempts(c, policy, coarse):
                triple = bypass(c, r, mode, changes)
                trial = admit(triple, c.origin, c.edits+((r, mode),))
                if trial is not None:
                    c = trial
                    break  # Recompute the union of all live users on the new graph.
            else:
                return c

    pools = {"S": strict}
    for policy in ("Z", "A", "F", "J"):
        pools[policy] = [rewrite(c, policy) for c in strict]
    # P's result is already in the J pool. Do not charge a second search.
    strict_winner = choose(strict, base)
    pools["P"] = [pools["J"][strict.index(strict_winner)]]
    winners = {p: choose(group, base) for p, group in pools.items()}
    return Search(pools, winners, failures, bound, truncated or bound.truncated)
