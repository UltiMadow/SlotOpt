"""Collect calibration observations before measuring any new application graph."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from benchmarks.phase28.calibrate import runtime, save
from slotopt.replay import load

ROOT = Path("results/phase29")
SPEC = load(Path("benchmarks/phase29/protocol.json"))
HISTORY = Path("results/phase28/stability")


def scenarios(width, archive):
    if str(width) not in SPEC["profiles"]:
        raise ValueError("unsupported calibration width")
    days = ([load(HISTORY/f"{n:02d}/prices.json") for n in range(1,17)]
            if width != 512 else [])
    days.extend(archive["observations"][str(width)])
    count = SPEC["scenarios"]["bert" if width == 512 else "generated"]
    result = [[p for p in day if p["slots"]==width] for day in days]
    if (len(result) != count or any([p["depth"] for p in group] != SPEC["profiles"][str(width)]
                                    for group in result)):
        raise ValueError("missing calibration")
    return result


def gather(dest):
    env = runtime()
    observed = {}
    for width,depths in SPEC["profiles"].items():
        groups = observed[width] = []
        for rep in range(5 if width=="512" else 1):
            group = []
            for depth in depths:
                args = [sys.executable,"-m","benchmarks.phase28.calibrate","unused",
                        "--worker",width,str(depth)]
                p = json.loads(subprocess.check_output(args,timeout=180))
                print(width,rep,depth,p["ring"],flush=True)
                group.append(p)
            groups.append(group)
    save(dest,dict(env=env,observations=observed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    gather(args.output)
