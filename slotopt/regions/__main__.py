"""recover: source, tape and new receipt path. --replay: verify the saved receipt."""
import argparse
import json
from pathlib import Path

from slotopt.contextual import digest
from slotopt.replay import load
from . import recover, replay


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source","tape","receipt"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--replay",action="store_true")
    cli.add_argument("--expected-source",help="digest of the trusted normalized source")
    cli.add_argument("--budget",default=10_000_000,type=int)
    args = cli.parse_args()
    s,t = load(args.source),load(args.tape)
    sid = args.expected_source if args.expected_source is not None else digest(s)
    if not args.replay:
        record,_ = recover(s,t,expected_source=sid,budget=args.budget)
        with args.receipt.open("x") as f:
            json.dump(record,f,allow_nan=False)
            f.write("\n")
    b = replay(s,t,load(args.receipt),expected_source=sid,budget=args.budget)
    print(json.dumps(dict(original=b.original,method=b.method,bound=b.plan.ids,work=b.work)))


if __name__=="__main__":
    main()
