"""Recover a shared DAG from two documents, or recheck a prior export."""
import argparse
import json
from pathlib import Path

from slotopt.bridge import VerifiedPlan
from slotopt.contextual import digest
from slotopt.lowering import write_case
from slotopt.replay import load
from slotopt.shared import recover, replay


def verify_export(src,t,directory):
    sid = digest(src)
    receipt = load(directory/"transport.json")
    checked = replay(src,t,receipt,expected_source=sid)
    paths = [directory/(file+".json") for file in ("source","program","witness")]
    exported = VerifiedPlan.from_files(*paths,expected_source=sid,budget=3_000_000)
    if checked.ids!=exported.ids:
        raise ValueError("newly bound program differs from the receipt")
    return checked


def export(src,t,directory):
    result = recover(src,t,expected_source=digest(src))
    write_case(directory,result.case)
    with (directory/"transport.json").open("x") as f:
        json.dump(result.record(),f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    return verify_export(src,t,directory)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--demo",help="e.g. join-16-2/interleaved")
    choice.add_argument("--source",type=Path,help="trusted source file")
    ap.add_argument("--target",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--replay",action="store_true")
    args = ap.parse_args()
    if args.demo:
        if args.target:
            ap.error("use --target only with --source")
        item = load(Path("results/phase33/held/flat.json"))[args.demo]
        src,t = item["src"],item["target"]
    else:
        if not args.target:
            ap.error("missing original --target")
        src,t = load(args.source),load(args.target)
    plan = (verify_export if args.replay else export)(src,t,args.folder)
    print(json.dumps(dict(original=digest(t),bound=plan.ids,ends=plan.ends,
                          outputs=plan.graph.outputs,depth=plan.graph.counts().depth)))


if __name__=="__main__":
    main()
