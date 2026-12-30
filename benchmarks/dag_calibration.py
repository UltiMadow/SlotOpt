"""Measure both operand orders of mixed-level OpenFHE additions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.chain_calibration import measure
from slotopt.ckks import Client
from slotopt.replay import load


def additions(profile):
    depth = profile["depth"]
    slots = profile["slots"]
    client = Client(slots, depth)
    ev = client.evaluator
    rng = np.random.default_rng(21001)
    states = [client.encrypt(rng.uniform(-0.05, 0.05, slots))]
    weight = ev.encode(rng.uniform(0.5, 1, slots))
    for _ in range(depth):
        states.append(ev.mul(states[-1], weight))
    samples = {}
    for a, left in enumerate(states):
        for b, right in enumerate(states):
            if a == b:
                continue
            samples[f"{a},{b}"] = measure(lambda: ev.add(left, right), 11)
            out = ev.add(left, right)
            if (out.GetLevel() != max(a, b) or out.GetNoiseScaleDeg() != 2
                    or left.GetLevel() != a or right.GetLevel() != b
                    or not np.isclose(out.GetScalingFactor(), profile["scales"][max(a, b)],
                                      rtol=1e-12, atol=0)):
                raise ValueError("unexpected addition metadata")
    return dict(samples=samples, prices={k: median(v) for k, v in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = {k: additions(p) for k, p in load(args.base).items()}
    record["base"] = sha256(args.base.read_bytes()).hexdigest()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
