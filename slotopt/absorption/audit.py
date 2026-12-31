"""Create or replay a read receipt against a trusted local source and two tapes."""
import argparse
import json
from pathlib import Path

from .evidence import compare, replay
from ..contextual import digest
from ..replay import load


def read_case(folder):
    return tuple(load(folder/(name+".json")) for name in ("source","program","witness"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before",type=Path)
    parser.add_argument("after",type=Path)
    parser.add_argument("--nodes",type=int,nargs="+",required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export",type=Path)
    group.add_argument("--receipt",type=Path)
    options = parser.parse_args()
    raw = read_case(options.before)
    new = read_case(options.after)
    sid = digest(raw[0])
    if options.receipt:
        result = replay(raw,new,options.nodes,load(options.receipt),expected_source=sid)
    else:
        result = compare(raw,new,options.nodes,expected_source=sid)
        with options.export.open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    print(json.dumps(result["after"],allow_nan=False))


if __name__=="__main__":
    main()
