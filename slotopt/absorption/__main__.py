"""Rewrite a trusted v2 source, retaining any unselected readers of the route."""
import argparse
import json
from pathlib import Path

from . import checked, reads
from ..bridge import VerifiedPlan
from ..contextual import digest
from ..lowering import write_case
from ..replay import load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("seed",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--nodes",nargs="+",type=int,help="one-based source nodes, default all eligible")
    args = ap.parse_args()
    raw = tuple(load(args.seed/(name+".json")) for name in ("source","program","witness"))
    sid = digest(raw[0])
    original = VerifiedPlan.from_case(raw,expected_source=sid)
    selected = args.nodes or sorted(reads(raw))
    if not selected:
        ap.error("no eligible conversion")
    plan,triple = checked(raw,selected,expected_source=sid)
    files = write_case(args.output,triple)
    if VerifiedPlan.from_files(*files,expected_source=sid).ids!=plan.ids:
        raise ValueError("artifact changed")
    print(json.dumps(dict(nodes=selected,seed=original.program_id,ids=plan.ids,
                          depth=plan.graph.counts().depth,masks=plan.graph.counts().masks)))


if __name__=="__main__":
    main()
