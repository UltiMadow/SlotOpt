"""Fixed-topology, finite-family DAG layout optimization for v1 sources."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .chain_kernels import P, WIDE, layouts, linear_edges, shifts
from .chain_search import ChainSearch, Edge, Infeasible
from .replay import load


def calibration(base, additions, slots):
    key = str(slots)
    extra = load(additions)
    if extra["base"] != sha256(Path(base).read_bytes()).hexdigest():
        raise ValueError("mixed-level calibration belongs to a different profile")
    return load(base)[key] | {"mixed": extra[key]["prices"]}


def source_for(n, batch, nodes, outputs):
    """Build a v1 graph from (matrix, parent), ('square', p) or ('add', p, q)."""
    periodic = list(range(n*batch))*4
    ops = []
    for op, *args in nodes:
        if isinstance(op, str):
            ops.append(dict(op=op, args=args))
        else:
            ops.append(dict(op="linear", args=args, weights=np.asarray(op).tolist()))
    return dict(version=1, features=n, batch=batch, input=periodic, nodes=ops,
                outputs=[dict(node=i, slots=periodic.copy()) for i in outputs])


@dataclass(frozen=True)
class Live:
    layout: str
    level: int
    # Each entry is a physical encoding and its outgoing rotation offsets.
    # No entry for an alternate encoding until the conversion has been paid.
    views: tuple = ()


@dataclass(frozen=True)
class Choice:
    dst: str
    edge: Edge | None = None

    def label(self):
        return self.edge.label() if self.edge else self.dst


@dataclass(frozen=True)
class Plan:
    score: int
    choices: tuple
    live: tuple
    offsets: frozenset
    levels: tuple

    def label(self):
        return " | ".join(c.label() for c in self.choices)


def compatible(src, dst):
    return src == dst or (src not in WIDE and dst not in WIDE and P in (src, dst))


def rotation_cost(prices, count):
    if count < 2:
        return count*prices["rotate"]
    return prices["prep"]+count*prices["fast"]


class DAG:
    def __init__(self, source, profile, *, widths, reserve=0, key_cap=None,
                 share=True, limit=1_000_000):
        self._source = json.dumps(source, separators=(",", ":"), allow_nan=False)
        n, batch = source["features"], source["batch"]
        if any(type(i) is not int or i < 1 for i in (n, batch)):
            raise ValueError("invalid dimensions")
        self.n, self.batch = n, batch
        self.width = 4*n*batch
        bounds = ChainSearch((), profile, reserve=reserve, key_cap=key_cap, limit=limit)
        self.context, self.prices = bounds.context, bounds.prices
        if self.width != self.context.slots or profile["unit"] != "ns":
            raise ValueError("incompatible width or cost unit")
        self.mixed = dict(profile["mixed"])
        if any(type(v) is not int or v < 0 for v in self.mixed.values()):
            raise ValueError("invalid mixed-level prices")
        self.max_level, self.key_cap, self.limit = bounds.max_level, key_cap, limit
        self.share = share
        widths = tuple(sorted(set(widths)))
        if not widths or any(type(b) is not int or not 1 <= b <= n for b in widths):
            raise ValueError("invalid baby widths")
        self.outputs = tuple(o["node"] for o in source["outputs"])
        self.nodes, self.stages, self.sizes = [], [], [n]
        self.last = [-1]*(len(source["nodes"])+1)
        for i, node in enumerate(source["nodes"], 1):
            op, args = node["op"], tuple(node["args"])
            if (op not in ("linear", "square", "add") or len(args) != 1+(op == "add")
                    or any(type(p) is not int or not 0 <= p < i for p in args)):
                raise ValueError(f"unsupported node or non-topological inputs at {i}")
            for p in args:
                self.last[p] = i
            size = self.sizes[args[0]]
            if op == "linear":
                w = np.asarray(node["weights"])
                if (w.ndim != 2 or w.shape[1] != size or w.dtype.kind not in "iuf"
                        or not np.isfinite(w).all()):
                    raise ValueError("invalid linear map")
                w.setflags(write=False)
                op = w
                size = len(w)
                # Input conversions are selected separately and can span consumers.
                stage = [Choice(e.dst, e) for e in linear_edges(w, n, batch, widths)
                         if e.src == e.via]
            else:
                if any(self.sizes[p] != size for p in args):
                    raise ValueError("incompatible add shapes")
                stage = [Choice(dst) for dst in layouts(size, n)]
            if i in self.outputs:
                stage = [c for c in stage if c.dst == P]
            self.nodes.append((op, *args))
            self.stages.append(tuple(stage))
            self.sizes.append(size)
        if (not self.nodes or not self.outputs or
                any(type(p) is not int or not 0 <= p <= len(self.nodes) or self.sizes[p] != n
                    for p in self.outputs) or source != source_for(n, batch, self.nodes, self.outputs)):
            raise ValueError("expected v1 DAG with periodic public interfaces")
        for p in self.outputs:
            self.last[p] = len(self.nodes)+1
        if -1 in self.last:
            raise ValueError("unused source node")
        self.initial = Plan(0, (), ((0, Live(P, 0)),), frozenset(), (0,))

    def extend(self, plan, choice):
        i = len(plan.choices)+1
        op, *args = self.nodes[i-1]
        live = dict(plan.live)
        edge = choice.edge
        dst = choice.dst
        desired = edge.src if edge else dst
        if any(not compatible(live[p].layout, desired) for p in args):
            return None
        levels = [live[p].level + int(live[p].layout != desired) for p in args]
        if not edge and op == "square" and live[args[0]].layout != dst:
            return None
        depth = max(levels)+(edge.depth if edge else int(op == "square"))
        if depth > self.max_level:
            return None
        keys = set(plan.offsets)
        score = plan.score
        for p in args:
            v = live[p]
            views = dict(v.views)

            def rotate(layout, level, offsets):
                # Reprice the complete hoist group when adding another use.
                keys.update(offsets)
                old = views.get(layout, ())
                new = tuple(sorted(set(old).union(offsets))) if self.share else old+tuple(offsets)
                views[layout] = new
                row = self.prices[level]
                return rotation_cost(row, len(new))-rotation_cost(row, len(old))

            if desired != v.layout and desired not in views:
                steps = shifts(v.layout, desired, self.n)
                score += rotate(v.layout, v.level, [k*self.batch for k in steps if k])
                score += len(steps)*self.prices[v.level]["mul"]
                score += (len(steps)-1)*self.prices[v.level+1]["add"]
                views[desired] = ()
            if edge and edge.kernel == "diagonal":
                babies = sorted({(k % edge.baby)*self.batch for k in edge.active}-{0})
                score += rotate(desired, levels[0], babies)
                # The local kernel table already includes its isolated baby group.
                score -= rotation_cost(self.prices[levels[0]], len(babies))
            if not self.share and desired != v.layout:
                del views[desired]
            live[p] = Live(v.layout, v.level, tuple(sorted(views.items())))

        if edge:
            keys.update(edge.offsets)
            score += edge.price(self.prices, levels[0])
        elif op == "square":
            score += self.prices[levels[0]]["square"]
        elif levels[0] == levels[1]:
            score += self.prices[depth]["add"]
        else:
            score += self.mixed[f"{levels[0]},{levels[1]}"]
        if self.key_cap is not None and len(keys) > self.key_cap:
            return None
        live[i] = Live(dst, depth)
        boundary = tuple((p, state) for p, state in live.items() if self.last[p] > i)
        return Plan(score, plan.choices+(choice,), boundary, frozenset(keys), plan.levels+(depth,))

    def successors(self, plan, visits, canonical=False):
        for c in self.stages[len(plan.choices)]:
            if canonical and (c.dst not in (P, "blocks") or
                              (c.edge and (c.edge.src not in (P, "blocks")
                                           or c.edge.kernel == "split"))):
                continue
            visits[0] += 1
            if visits[0] > self.limit:
                raise RuntimeError("DAG transition budget exhausted")
            child = self.extend(plan, c)
            if child is not None:
                yield child

    def enumerate_paths(self, greedy=False):
        """Unmerged traversal. Whole-target recount provides the independent oracle."""
        visits = [0]

        def visit(plan):
            if len(plan.choices) == len(self.nodes):
                yield plan
                return
            children = self.successors(plan, visits)
            if greedy:
                children = sorted(children, key=lambda p: p.score)
            for child in children:
                yield from visit(child)
        yield from visit(self.initial)

    def solve(self, policy="dp"):
        if policy == "greedy":
            best = next(self.enumerate_paths(greedy=True), None)
        elif policy == "exhaustive":
            best = min(self.enumerate_paths(), key=lambda p: p.score, default=None)
        elif policy in ("dp", "canonical"):
            visits = [0]
            frontier = [self.initial]
            for _ in self.nodes:
                choices = {}
                for plan in frontier:
                    for child in self.successors(plan, visits, policy == "canonical"):
                        key = child.live, child.offsets if self.key_cap is not None else None
                        if key not in choices or child.score < choices[key].score:
                            choices[key] = child
                frontier = choices.values()
            best = min(frontier, key=lambda p: p.score, default=None)
        else:
            raise ValueError("unknown DAG policy")
        if best is None:
            raise Infeasible("no complete DAG under the requested constraints")
        return best

    def export(self, plan):
        from .dag_lowering import lower
        replay = self.initial
        for stage, c in zip(self.stages, plan.choices, strict=True):
            if c not in stage:
                raise ValueError("unknown DAG candidate")
            replay = self.extend(replay, c)
            if replay is None:
                raise ValueError("infeasible DAG candidate")
        if replay != plan:
            raise ValueError("inconsistent DAG plan")
        return lower(self, plan, json.loads(self._source))

    def compile(self, plan, *, output=None, budget=60_000_000):
        from .bridge import VerifiedPlan
        from .dag_lowering import recount
        from .lowering import write_case
        case = self.export(plan)
        verified = VerifiedPlan.from_case(case, budget=budget)
        graph = verified.graph
        depths = graph.depths()
        if (recount(graph, self.prices, self.mixed) != plan.score
                or frozenset(graph.counts().offsets) != plan.offsets
                or tuple(depths[r] for r in (0, *verified.ends)) != plan.levels):
            raise ValueError("physical DAG disagrees with predicted schedule")
        if output is not None:
            files = write_case(output, case)
            if VerifiedPlan.from_files(*files, budget=budget).ids != verified.ids:
                raise ValueError("DAG export digest mismatch")
        return verified

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new export directory")
    parser.add_argument("--base", type=Path, default=Path("results/phase20/calibration.json"))
    parser.add_argument("--additions", type=Path, default=Path("results/phase21/additions.json"))
    parser.add_argument("--widths", required=True, type=int, nargs="+")
    parser.add_argument("--policy", choices=("dp", "canonical", "greedy", "exhaustive"), default="dp")
    parser.add_argument("--no-share", action="store_true")
    parser.add_argument("--reserve", type=int, default=0)
    parser.add_argument("--key-cap", type=int)
    parser.add_argument("--limit", type=int, default=1_000_000)
    parser.add_argument("--budget", type=int, default=60_000_000)
    args = parser.parse_args()
    try:
        source = load(args.source)
        profile = calibration(args.base, args.additions, len(source["input"]))
        dag = DAG(source, profile, widths=args.widths, reserve=args.reserve, key_cap=args.key_cap,
                  limit=args.limit, share=not args.no_share)
        plan = dag.solve(args.policy)
        result = dag.compile(plan, output=args.output, budget=args.budget)
        counts = result.graph.counts()
        print(json.dumps(dict(path=plan.label(), predicted_ns=plan.score, levels=plan.levels,
                              offsets=sorted(plan.offsets), peak_live=counts.peak_live,
                              context_depth=dag.context.depth, program=result.program_id,
                              source=result.source_id, witness=result.witness_id)))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
