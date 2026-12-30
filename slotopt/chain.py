"""Select, lower and independently validate a chain from a trusted v1 source."""

import argparse
from collections import Counter
import json
from math import isfinite, isqrt
from pathlib import Path as Directory

import numpy as np

from .bridge import VerifiedPlan
from .chain_kernels import P, emit, graph_charges, linear_edges, slots, square_edges
from .chain_search import ChainSearch, Path
from .lowering import Export, write_case
from .replay import load


def source_for(layers, n, batch):
    """Matrices and the literal 'square' form an ordered, single-input model."""
    nodes = []
    for i, layer in enumerate(layers):
        if isinstance(layer, str) and layer == "square":
            nodes.append(dict(op="square", args=[i]))
        else:
            nodes.append(dict(op="linear", args=[i], weights=np.asarray(layer).tolist()))
    periodic = list(range(n*batch))*4
    return dict(version=1, features=n, batch=batch, input=periodic, nodes=nodes,
                outputs=[dict(node=len(nodes), slots=periodic.copy())])


def magnitude(layers, n, bound):
    """Float64 screening estimate for logical boundaries, not a CKKS error proof."""
    if not isfinite(bound) or bound < 0:
        raise ValueError("invalid input bound")
    values = np.full(n, bound, dtype=float)
    peaks = [float(bound)]
    with np.errstate(over="ignore", invalid="ignore"):
        for layer in layers:
            if layer is None:
                values = np.square(values)
            else:
                values = np.abs(layer.astype(float)) @ values
            if not np.isfinite(values).all():
                raise ValueError("non-finite range estimate")
            peaks.append(float(values.max()))
    return peaks


class Chain:
    def __init__(self, source, profile, *, widths=None, reserve=0, key_cap=None,
                 limit=1_000_000, input_bound=None, range_limit=None):
        self._source = json.dumps(source, allow_nan=False, separators=(",", ":"))
        n, batch = source["features"], source["batch"]
        if type(n) is not int or type(batch) is not int or min(n, batch) < 1:
            raise ValueError("invalid chain dimensions")
        self.n, self.batch = n, batch
        if profile["slots"] != 4*n*batch or profile.get("unit") != "ns":
            raise ValueError("incompatible calibration width or cost unit")
        if widths is None:
            widths = range(1, n+1)
        self.widths = tuple(sorted(set(widths)))
        if not self.widths or any(type(b) is not int or not 1 <= b <= n for b in self.widths):
            raise ValueError("expected nonempty baby widths in [1,n]")
        size, layers, stages = n, [], []
        sizes = []
        for i, node in enumerate(source["nodes"]):
            if node["args"] != [i]:
                raise ValueError("chain requires the immediately preceding node")
            if node["op"] == "square":
                layers.append(None)
                stages.append(tuple(square_edges(size, n)))
            elif node["op"] == "linear":
                matrix = np.array(node["weights"])
                if (matrix.ndim != 2 or matrix.shape[1] != size or matrix.dtype.kind not in "iuf"
                        or not np.isfinite(matrix).all()):
                    raise ValueError("invalid matrix")
                matrix.setflags(write=False)
                layers.append(matrix)
                size = len(matrix)
                stages.append(tuple(linear_edges(matrix, n, batch, self.widths)))
            else:
                raise ValueError("only linear and square are supported")
            sizes.append(size)
        if not layers or size != n or source != source_for(
                ["square" if w is None else w for w in layers], n, batch):
            raise ValueError("expected a v1 chain with periodic input and output")
        self.layers, self.sizes = tuple(layers), tuple(sizes)
        self.peaks = None
        if input_bound is not None:
            self.peaks = magnitude(self.layers, n, input_bound)
        if range_limit is not None:
            if self.peaks is None or not isfinite(range_limit) or range_limit <= 0:
                raise ValueError("range screen requires input bound and positive finite limit")
            if max(self.peaks) > range_limit:
                raise ValueError("logical magnitude screen exceeded")
        self.search = ChainSearch(stages, profile, reserve=reserve, key_cap=key_cap, limit=limit)

    def choose(self, policy="dp"):
        if policy == "exhaustive":
            return self.search.exhaustive()
        if policy in ("dp", "greedy"):
            return self.search.solve(policy=policy)
        if policy not in ("standard", "hand"):
            raise ValueError("unknown strategy")
        # Fixed canonical boundaries and near-sqrt widths for both controls.
        # The standard path separates wide tiles. The hand path folds them.
        b = min(self.widths, key=lambda x: (abs(x-isqrt(self.n)), x))

        def control(i, edge):
            if edge.kernel == "square":
                return True
            split = policy == "standard" and edge.src == "blocks"
            return (edge.src in (P, "blocks") and edge.dst in (P, "blocks")
                    and edge.src == edge.via and edge.baby == b
                    and (edge.kernel == "split") == split)
        return self.search.solve(allowed=control)

    def export(self, path):
        src = json.loads(self._source)
        exporter = Export(4*self.n*self.batch)
        replay = self.search.initial
        for i, (stage, layer, size, edge) in enumerate(zip(
                self.search.stages, self.layers, self.sizes, path.edges, strict=True)):
            if edge not in stage:
                raise ValueError("edge outside candidate family")
            replay = self.search.extend(replay, edge)
            if replay is None:
                raise ValueError("path violates constraints")
            names = slots(edge.dst, size, self.n, self.batch)
            if layer is None:
                exporter.pointwise("square", [i], names)
            else:
                exporter.linear(i, layer, lambda w: emit(edge, w, self.n, self.batch), names)
        if replay != path or replay.states[-1].layout != P:
            raise ValueError("inconsistent path or terminal layout")
        return exporter.finish(src)

    def compile(self, path: Path, *, budget=60_000_000, output=None):
        case = self.export(path)
        plan = VerifiedPlan.from_case(case, budget=budget)
        predicted = Counter()
        for edge, state in zip(path.edges, path.states[:-1], strict=True):
            for delta, op, count in edge.charges:
                predicted[state.level+delta, op] += count
        graph = plan.graph
        depths = graph.depths()
        if (predicted != graph_charges(graph) or set(graph.counts().offsets) != path.offsets
                or tuple(depths[r] for r in (0, *plan.ends)) != tuple(s.level for s in path.states)):
            raise ValueError("selected cost schedule differs from verified graph")
        if output is not None:
            paths = write_case(output, case)
            if VerifiedPlan.from_files(*paths, budget=budget).ids != plan.ids:
                raise ValueError("export digest mismatch")
        return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Directory, help="trusted v1 source file")
    parser.add_argument("calibration", type=Directory)
    parser.add_argument("output", type=Directory, help="new export directory")
    parser.add_argument("--policy", choices=("dp", "greedy", "standard", "hand", "exhaustive"),
                        default="dp")
    parser.add_argument("--reserve", type=int, default=0)
    parser.add_argument("--key-cap", type=int)
    parser.add_argument("--widths", nargs="+", type=int)
    parser.add_argument("--budget", type=int, default=60_000_000)
    parser.add_argument("--input-bound", type=float)
    parser.add_argument("--range-limit", type=float)
    args = parser.parse_args()
    try:
        src = load(args.source)
        profile = load(args.calibration)[str(len(src["input"]))]
        chain = Chain(src, profile, widths=args.widths, reserve=args.reserve,
                      key_cap=args.key_cap, input_bound=args.input_bound, range_limit=args.range_limit)
        path = chain.choose(args.policy)
        plan = chain.compile(path, budget=args.budget, output=args.output)
        print(json.dumps(dict(policy=args.policy, predicted_ns=path.score, path=path.label(),
                              levels=[s.level for s in path.states], offsets=sorted(path.offsets),
                              range_estimate=chain.peaks, context_depth=profile["depth"],
                              source=plan.source_id, program=plan.program_id, witness=plan.witness_id)))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
