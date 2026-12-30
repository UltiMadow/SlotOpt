"""Freeze a chain comparison before running paired, checked CKKS timings."""

import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np

from examples.ffn_layout_probe import load_ffn
from slotopt.chain import Chain, source_for
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.replay import load


POLICIES = ("standard", "hand", "greedy", "dp", "exhaustive")


def band(n, longer=False):
    rng = np.random.default_rng(2020)
    keep = (np.arange(n)[None, :]-np.arange(n)[:, None]) % n < 3*n//4
    w, u = rng.uniform(-0.1, 0.1, (2, n, n))
    layers = [w*keep, "square"]
    if longer:
        layers.append(rng.uniform(-0.1, 0.1, (n, n))*keep)
    return [*layers, u]


def workloads(model, profiles):
    for name, n, batch in [("small", 8, 2), ("long", 8, 2), ("band128", 128, 8),
                           ("loose128", 128, 8), ("bert3", 128, 8), ("bert4", 128, 8)]:
        if name.startswith("bert"):
            w, u = load_ffn(model)
            h = n*int(name[-1])
            layers = [w[:h], "square", u[:, :h]]
        else:
            layers = band(n, name == "long")
        widths = (2, 3, 4) if n == 8 else None
        yield name, Chain(source_for(layers, n, batch), profiles[str(4*n*batch)],
                          widths=widths, reserve=int(name in ("small", "band128")),
                          input_bound=0.1)


def select(name, chain):
    paths = {}
    labels = {}
    for policy in POLICIES:
        path = chain.choose(policy)
        paths[path.label()] = path
        labels[policy] = path.label()
    if paths[labels["dp"]].score != paths[labels["exhaustive"]].score:
        raise AssertionError("DP disagrees with full enumeration")
    if name == "small":
        for path in chain.search.enumerate_paths():
            paths[path.label()] = path
    choices = [dict(path=key, score_ns=path.score,
                    policies=[k for k, v in labels.items() if v == key])
               for key, path in paths.items()]
    return choices, paths


def freeze(model, calibration, rounds):
    profiles = load(calibration)
    jobs, specs = [], {}
    for name, chain in workloads(model, profiles):
        choices, paths = select(name, chain)
        specs[name] = dict(widths=list(chain.widths), max_level=chain.search.max_level,
                           peaks=chain.peaks, choices=choices)
        jobs.append((name, chain, paths))
        print("selected", name, len(choices), flush=True)
    experiment = dict(profile=sha256(calibration.read_bytes()).hexdigest(), rounds=rounds,
                      input_seed=741, order_seed=2000, workloads=specs)
    return experiment, jobs


def measure(name, chain, paths, experiment):
    choices = experiment["workloads"][name]["choices"]
    context = chain.search.context
    client = Client(context.slots, context.depth)
    x = np.random.default_rng(experiment["input_seed"]).uniform(-0.1, 0.1, (chain.n, chain.batch))
    packed = np.tile(x.ravel(), 4)
    y = x
    for layer in chain.layers:
        y = y**2 if layer is None else layer @ y
    ref = (np.tile(y.ravel(), 4),)
    ct = client.encrypt(packed)
    runners, configs, samples = {}, [], []
    trusted = None
    for index, choice in enumerate(choices):
        path = paths[choice["path"]]
        plan = chain.compile(path)
        if trusted is not None and plan.source_id != trusted:
            raise AssertionError("different source for comparison")
        trusted = plan.source_id
        np.testing.assert_array_equal(plan.pack(x), packed)
        np.testing.assert_allclose(plan.reference(x), ref, rtol=0, atol=1e-12)
        pid = plan.program_id
        if pid not in runners:
            runners[pid] = CheckedRunner(plan, client)
        run = runners[pid](ct)
        for state, r in zip(path.states, (0, *plan.ends), strict=True):
            step = run.steps[r]
            if step.level != state.level or not isclose(step.scale, state.scale, rel_tol=1e-12):
                raise ValueError("observed context differs from calibration")
        counts = plan.graph.counts()
        configs.append(dict(name=name, index=index, policies=" ".join(choice["policies"]),
                            predicted_ns=path.score, depth=context.depth, level=counts.depth,
                            offsets=len(path.offsets), rotations=counts.rotations,
                            fast=sum(s.fast for s in run.steps), products=counts.products,
                            masks=counts.masks, squares=counts.squares, warmup_error=check_final(client, run, ref),
                            source=trusted, program=pid, witness=plan.witness_id, path=path.label()))
        del run, plan
    print("prepared", name, len(runners), flush=True)
    order_rng = random.Random(experiment["order_seed"])
    for pair in range(experiment["rounds"]):
        order = list(runners)
        order_rng.shuffle(order)
        for position, pid in enumerate(order):
            start = perf_counter_ns()
            result = runners[pid](ct, hoist=True)
            elapsed = perf_counter_ns()-start
            error = check_final(client, result, ref)
            samples.append(dict(name=name, pair=pair, position=position, program=pid,
                                elapsed_ns=elapsed, max_abs=error))
            del result
    for row in configs:
        row["median_ns"] = median(s["elapsed_ns"] for s in samples if s["program"] == row["program"])
    best = min(r["median_ns"] for r in configs)
    for row in configs:
        row["regret_pct"] = round(100*(row["median_ns"]/best-1), 4)
        if row["policies"] or not row["regret_pct"]:
            print(name, row["policies"], round(row["median_ns"]/1e6, 3),
                  row["regret_pct"], flush=True)
    return configs, samples


def write_csv(filename, rows):
    with filename.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive round count required")
    experiment, jobs = freeze(args.model, args.calibration, args.rounds)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump(experiment, stream, indent=2, allow_nan=False)
        stream.write("\n")
    configs, samples = [], []
    for name, chain, paths in jobs:
        rows, times = measure(name, chain, paths, experiment)
        configs.extend(rows)
        samples.extend(times)
    write_csv(args.output / "strategies.csv", configs)
    write_csv(args.output / "samples.csv", samples)


if __name__ == "__main__":
    main()
