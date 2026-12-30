"""Optimize a local three-file v3 case and recheck the written artifact."""

import argparse
import json
from pathlib import Path

from .bridge import VerifiedPlan
from .lowering import write_case
from .reductions import search
from .replay import load
from .validation import DEFAULT_BUDGET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="directory of trusted source and checked seed")
    parser.add_argument("output", type=Path, help="new directory for the winner")
    parser.add_argument("--policy", choices=("S", "Z", "A", "F", "P", "J"), default="J")
    parser.add_argument("--reuse", choices=("none", "tree", "semantic"), default="semantic")
    parser.add_argument("--structures", type=int, default=32)
    parser.add_argument("--probes", type=int, default=65536)
    parser.add_argument("--work", type=int, default=DEFAULT_BUDGET)
    args = parser.parse_args()
    try:
        case = tuple(load(args.input / (s+".json")) for s in ("source", "program", "witness"))
        result = search(case, structures=args.structures, probes=args.probes, work=args.work,
                        reuse=args.reuse)
        best = result.winners[args.policy]
        seed = result.pools["S"][0]
        files = write_case(args.output, best.case)
        bound = VerifiedPlan.from_files(*files, expected_source=seed.plan.source_id, budget=args.work)
        if bound.ids != best.plan.ids:
            raise ValueError("exported snapshot changed")
    except (ValueError, OSError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(dict(policy=args.policy, origin=best.origin, edits=best.edits,
                          before=seed.cost, after=best.cost, steps=len(bound.graph.ops),
                          structures=len(result.pools["S"]), probes=result.probes.used,
                          truncated=result.truncated, failures=result.failures,
                          source=bound.source_id, program=bound.program_id, witness=bound.witness_id)))


if __name__ == "__main__":
    main()
