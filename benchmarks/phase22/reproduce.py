"""Check paired archives and regenerate the small frozen selections offline."""

import argparse
import json
from pathlib import Path
import tempfile

from slotopt.replay import load
from .audit import audit_local
from .design import CONFIG, check_inputs
from .freeze import selection
from .summary import aggregate, read, require


def stable(row):
    return {k: v for k, v in row.items() if k not in ("compile_ns", "check_bind_ns")}


def equivalent(got, frozen):
    require(list(got) == list(frozen), "changed policy order")
    for policy in got:
        a, b = stable(got[policy]), stable(frozen[policy])
        # JSON turns in-memory tuples into lists.
        require(json.loads(json.dumps(a)) == b, f"unreproduced decision for {policy}")


def check_archive(root):
    computed = aggregate(root)
    for key, rows in computed.items():
        saved = read(root / f"{key}.csv")
        require(len(rows) == len(saved), f"wrong length for {key}")
        for a, b in zip(rows, saved, strict=True):
            require({k: str(v) for k, v in a.items()} == b, f"changed evidence in {key}")
    return load(root / "selection.json")["cases"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/phase22"))
    parser.add_argument("--model", type=Path, help="also regenerate all large targets")
    args = parser.parse_args()
    check_inputs()
    original = check_archive(args.archive)
    repeat = check_archive(args.archive / "repeat")
    count = 0
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name in CONFIG["cases"]:
            equivalent(repeat[name], original[name])
            if args.model or next(iter(original[name].values()))["slots"] == 64:
                plans = selection(root, name, args.model)
                equivalent(plans, original[name])
                count += len(plans)
        require(list(audit_local(root)) == load(args.archive / "local.json"),
                "different local mutations")
    print(count, "selections regenerated, both timing archives and local mutations checked")


if __name__ == "__main__":
    main()
