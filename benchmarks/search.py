"""Calibrate primitives separately, freeze plan choices, then measure them."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import numpy as np

from benchmarks.run import measure, metadata
from slotopt.ckks import Client
from slotopt.schedule import candidates, choose, estimate


MODELS = ("rotations", "ignore_conversion", "full")


def calibrate(path, slots, seed, *, hoisting=False):
    """Suffix 0/1/2 counts preceding plaintext products, not modulus levels."""
    client = Client(slots, depth=2)
    ev = client.evaluator
    offsets = [v for v in (1, 3, 16, 64, 512) if v < slots]
    client.cc.EvalRotateKeyGen(client.keys.secretKey, offsets)
    rng, order = np.random.default_rng(seed), random.Random(seed)
    p = ev.encode(rng.uniform(-1, 1, slots))
    x = client.encrypt(rng.uniform(-1, 1, slots))
    y = ev.mul(x, p)
    z = ev.mul(y, p)
    ops = {
        "rot0": lambda k: ev.rotate(x, k),
        "rot1": lambda k: ev.rotate(y, k),
        "rot2": lambda k: ev.rotate(z, k),
        "mul0": lambda k: ev.mul(x, p),
        "mul1": lambda k: ev.mul(y, p),
        "add1": lambda k: ev.add(y, y),
        "add2": lambda k: ev.add(z, z),
    }
    if hoisting:
        digits_x, digits_y = ev.precompute(x), ev.precompute(y)
        ops.update(prep0=lambda k: ev.precompute(x), prep1=lambda k: ev.precompute(y),
                   fast0=lambda k: ev.fast_rotate(x, k, digits_x),
                   fast1=lambda k: ev.fast_rotate(y, k, digits_y))
        config = metadata(client, seed, 25)
        config.update(warmup=len(offsets), offsets=offsets, key_scope="calibration offsets",
                      timing="one primitive, wall ms, randomized order per round")
        path.with_suffix(".json").write_text(json.dumps(config, indent=2) + "\n")
    samples = {key: [] for key in ops}
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["op", "iteration", "rotation_offset", "ms"])
        for iteration in range(-len(offsets), 25):
            names = list(ops)
            order.shuffle(names)
            k = offsets[iteration % len(offsets)]
            for name in names:
                start = time.perf_counter_ns()
                out = ops[name](k)
                ms = (time.perf_counter_ns() - start) / 1e6
                del out
                writer.writerow([name, iteration, k if name.startswith(("rot", "fast")) else 0, ms])
                if iteration >= 0:
                    samples[name].append(ms)
    return {key: float(np.median(v)) for key, v in samples.items()}


def design(n, batch, slots, costs, full):
    feasible = {mode: list(candidates(n, batch, slots, fixed=mode == "fixed"))
                for mode in ("free", "fixed")}
    estimates = {p: estimate(n, batch, slots, p) for plans in feasible.values() for p in plans}
    pools, choices = {}, {}
    for mode, plans in feasible.items():
        chosen = {model: choose(plans, estimates, costs, model=model) for model in MODELS}
        if full:
            pool = set(plans)
        else:
            # One minimum-rotation split per replication plus calibrated winners
            # and predeclared controls for r=1. No plan timings used here.
            pool = set(chosen.values())
            for r in sorted({p.r for p in plans}):
                pool.add(choose([p for p in plans if p.r == r], estimates, costs,
                                model="rotations"))
            pool.update(p for p in plans if p.r == 1 and p.b in (8, 13, 16))
        pools[mode], choices[mode] = pool, chosen
    # Both policies share the very same r=1 measurements.
    common = {p for p in pools["fixed"] | pools["free"] if p.r == 1}
    for pool in pools.values():
        pool.update(common)
    return feasible, pools, choices


def study(dest, n, batch, *, slots=4096, seed=73, repeats=10, full=False):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    costs = calibrate(dest / "calibration.csv", slots, seed + 1)
    feasible, pools, choices = design(n, batch, slots, costs, full)
    plans = sorted(pools["free"] | pools["fixed"])
    design_data = dict(costs=costs, measured_cases=[asdict(p) for p in plans],
                       selected={m: {k: asdict(v) for k, v in picks.items()}
                                 for m, picks in choices.items()})
    (dest / "design.json").write_text(json.dumps(design_data, indent=2) + "\n")
    print(f"{len(plans)} measured schedules at n={n}, batch={batch}", flush=True)
    samples = measure(dest / "timings.csv", plans, n=n, slots=slots, batch=batch,
                      depth=2, seed=seed, repeats=repeats)
    medians = {p: float(np.median(v)) for p, v in samples.items()}
    with (dest / "selection.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["n", "batch", "boundary", "candidates", "measured", "model",
                         "r", "b", "median_ms", "best_r", "best_b", "best_ms", "gap_pct"])
        for mode, pool in pools.items():
            best = min(sorted(pool), key=medians.get)
            for model, p in choices[mode].items():
                writer.writerow([n, batch, mode, len(feasible[mode]), len(pool), model,
                                 p.r, p.b, medians[p], best.r, best.b, medians[best],
                                 100*(medians[p]/medians[best]-1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/search")
    parser.add_argument("--n", type=int, choices=[8, 16, 32, 64], default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    study(args.output, args.n, args.batch, seed=args.seed, repeats=args.repeats,
          full=args.n <= 16)
