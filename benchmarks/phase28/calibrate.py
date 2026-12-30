"""Independent primitive and setup profiles. Each configuration gets its own process."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns as now

from benchmarks.chain_calibration import calibrate, measure
from benchmarks.dag_calibration import additions
from slotopt.ckks import Client
from slotopt.replay import load

ROOT = Path("results/phase28")
SPEC = load(Path("benchmarks/phase28/protocol.json"))


def runtime():
    if any(os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("run with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    return dict(python=platform.python_version(), openfhe=version("openfhe"),
                numpy=version("numpy"), threads=1, platform=platform.platform())


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def profile(slots, depth):
    p = calibrate(slots, depth, SPEC["calibration"])
    mixed = additions(p)
    p.update(mixed=mixed["prices"], mixed_raw=mixed["samples"])
    raw = dict(context=[], square_key=[], rotation_key=[])
    offsets = [1,2,3]
    for trial in range(SPEC["setup_repeats"]):
        t0 = now()
        client = Client(slots, depth)
        t1 = now()
        client.cc.EvalMultKeyGen(client.keys.secretKey)
        t2 = now()
        client.cc.EvalRotateKeyGen(client.keys.secretKey, offsets)
        t3 = now()
        raw["context"].append(t1-t0)
        raw["square_key"].append(t2-t1)
        raw["rotation_key"].append(round((t3-t2)/len(offsets)))
    vector = [0.5]*slots
    raw["encode"] = measure(lambda: client.evaluator.encode(vector), SPEC["calibration"])
    p.update(ring=client.cc.GetRingDimension(), scaling_mod_bits=50,
             setup={k:round(median(v)) for k,v in raw.items()}, setup_raw=raw)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--worker", type=int, nargs=2)
    args = ap.parse_args()
    env = runtime()
    if args.worker:
        print(json.dumps(profile(*args.worker), allow_nan=False))
    else:
        profiles = []
        for slots in SPEC["slots"]:
            for depth in SPEC["depths"]:
                if slots < 32 and depth == 4:
                    continue
                output = subprocess.check_output([sys.executable, "-m", "benchmarks.phase28.calibrate",
                    str(args.output), "--worker", str(slots), str(depth)], timeout=SPEC["timeout_s"])
                p = json.loads(output)
                print(slots, depth, p["ring"], p["setup"], flush=True)
                profiles.append(p)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        save(args.output, dict(env=env, profiles=profiles))
