"""Calibrate CKKS primitives independently of any search or network data."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from slotopt.ckks import Client


def measure(fn, repeats):
    fn()
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        value = fn()
        samples.append(perf_counter_ns()-start)
        del value
    return samples


def calibrate(slots, depth=4, samples=11):
    if slots < 2 or samples < 1:
        raise ValueError("need two slots and a positive sample count")
    client = Client(slots, depth)
    cc, ev = client.cc, client.evaluator
    cc.EvalMultKeyGen(client.keys.secretKey)
    cc.EvalRotateKeyGen(client.keys.secretKey, [1])
    rng = np.random.default_rng(20001)
    x = client.encrypt(rng.uniform(-0.05, 0.05, slots))
    pt = ev.encode(rng.uniform(0.5, 1, slots))
    raw, scales = [], []
    for level in range(depth+1):
        if x.GetLevel() != level or x.GetNoiseScaleDeg() != 2:
            raise ValueError("unexpected calibration state")
        scales.append(x.GetScalingFactor())
        digits = ev.precompute(x)
        y = ev.rotate(x, 1)
        ops = dict(rotate=lambda: ev.rotate(x, 1), prep=lambda: ev.precompute(x),
                   fast=lambda: ev.fast_rotate(x, 1, digits), add=lambda: ev.add(x, y))
        if level < depth:
            ops.update(mul=lambda: ev.mul(x, pt), square=lambda: ev.square(x))
        raw.append({name: measure(fn, samples) for name, fn in ops.items()})
        if level < depth:
            x = ev.mul(x, pt)
    prices = [{k: round(median(v)) for k, v in row.items()} for row in raw]
    return dict(slots=slots, depth=depth, scales=scales, mode=cc.GetScalingTechnique().name,
                openfhe=version("openfhe"), unit="ns", prices=prices, samples=raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slots", type=int, nargs="+", default=[64, 4096])
    parser.add_argument("--depth", type=int, default=4)
    args = parser.parse_args()
    rows = {str(s): calibrate(s, args.depth) for s in args.slots}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for key, profile in rows.items():
        print(key, profile["prices"])


if __name__ == "__main__":
    main()
