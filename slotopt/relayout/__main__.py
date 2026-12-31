"""Recover the interior layout and export a checked copy to a new directory."""
import argparse
import json
from pathlib import Path

from . import recover
from ..bridge import VerifiedPlan
from ..contextual import digest
from ..lowering import write_case
from ..replay import load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("target",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--budget",type=int,default=1_000_000)
    args = ap.parse_args()
    src = load(args.source)
    sid = digest(src)
    plan,triple = recover(src,load(args.target),expected_source=sid,budget=args.budget)
    files = write_case(args.output,triple)
    if plan.ids!=VerifiedPlan.from_files(*files,expected_source=sid,budget=args.budget).ids:
        raise ValueError("export changed")
    print(json.dumps(dict(ids=plan.ids,shared=triple[2]["blocks"][0],work=plan.work)))


if __name__=="__main__":
    main()
