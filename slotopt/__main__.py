"""Select a QKV plan for an input layout and optionally validate an integer fixture."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .compiler import Layout
from .routing import DEFAULT_BUDGET, verify_routes, weight_labels
from .schedule import candidates, choose, compile_case, estimate
from .verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--slots", type=int, default=4096)
    parser.add_argument("--fixed", action="store_true", help="charge for encrypted replication")
    parser.add_argument("--shifted", action="store_true", help="also try shifting complete tiles with --fixed")
    parser.add_argument("--gather-width", type=int, default=0,
                        help="also try a grouped gather for --fixed (0 disables)")
    parser.add_argument("--max-offsets", type=int)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--design", type=Path, help="design.json from benchmarks.search or benchmarks.joint")
    parser.add_argument("--verify", action="store_true", help="check a seeded integer fixture")
    parser.add_argument("--verify-routes", action="store_true",
                        help="check all symbolic weight routes for the chosen schedule")
    args = parser.parse_args()
    try:
        plans = list(candidates(args.n, args.batch, args.slots, fixed=args.fixed,
                                gather_width=args.gather_width, shifted=args.shifted))
        design = json.loads(args.design.read_text()) if args.design else {}
        costs = design["costs"] if args.design else {}
        model = design.get("model", "full") if args.design else "rotations"
        if "slots" in design and args.slots != design["slots"]:
            raise ValueError("slot count differs from the calibration")
        stats = {p: estimate(args.n, args.batch, args.slots, p) for p in plans}
        p = choose(plans, stats, costs, model=model, max_offsets=args.max_offsets,
                   max_depth=args.max_depth)
        result = dict(model=model, boundary="fixed" if args.fixed else "free",
                      candidates=len(plans), selected=asdict(p), rotations=stats[p].rotations,
                      offsets=len(stats[p].offsets), weight_products=stats[p].products,
                      masks=stats[p].masks, depth=stats[p].depth)
        if model == "hoisted":
            result["estimated_online_ms"] = stats[p].score(costs, model)
        if args.verify or args.verify_routes:
            layout = Layout(args.n, args.batch, args.slots, p.r)
            boundary = Layout(args.n, args.batch, args.slots) if args.fixed else layout
        if args.verify_routes:
            st = stats[p]
            count = st.rotations + st.products + st.masks + st.additions + max(0, st.masks-1)
            if (count + 3*args.n)*args.slots > DEFAULT_BUDGET:
                raise ValueError("reduce dimensions for routing verification")
            labelled = compile_case(weight_labels(args.n), layout, p)
            result["routing"] = asdict(verify_routes(labelled, boundary))
        if args.verify:
            if args.n*args.batch*args.slots > 1_048_576:
                raise ValueError("reduce fixture dimensions for exact verification")
            rng = np.random.default_rng(7)
            w = rng.integers(-10, 11, (3, args.n, args.n))
            graph = compile_case(w, layout, p)
            witness = verify(graph, w, boundary)
            if witness is not None:
                raise ArithmeticError(witness)
            result["integer_fixture"] = "verified"
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
