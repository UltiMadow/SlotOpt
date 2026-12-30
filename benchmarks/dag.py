"""Freeze layout decisions, then measure checked DAGs with paired ciphertexts."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from benchmarks.chain import band, write_csv
from examples.ffn_layout_probe import load_ffn
from slotopt.ckks import Client
from slotopt.dag import DAG, calibration, source_for
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner


def workloads(model=None):
    w, _, u = band(8)
    yield "residual", source_for(8, 2, [(w, 0), ("square", 1), (u, 2), ("add", 0, 3)], [4]), 1
    yield "skip", source_for(8, 2, [(w, 0), ("square", 1), (u, 2), ("add", 1, 3)], [4]), 1
    yield "fork", source_for(8, 2, [(w, 0), (u, 1), (u.T, 1)], [2, 3]), 0
    yield "join", source_for(8, 2, [("square", 0), (u, 1), (u.T, 1), ("add", 2, 3)], [4, 2]), 0
    _, _, v = band(128)
    yield "fork128", source_for(128, 8, [("square", 0), (v, 1), (v.T, 1)], [2, 3]), 0
    if model:
        w, u = load_ffn(model)
        yield "bert4", source_for(128, 8, [(w, 0), ("square", 1), (u, 2), ("add", 0, 3)], [4]), 0


def select(source, profile, reserve, widths):
    options = dict(widths=widths, reserve=reserve)
    dag = DAG(source, profile, **options)
    private = DAG(source, profile, share=False, **options)
    picks = {k: (dag, dag.solve(k)) for k in ("canonical", "greedy", "dp")}
    best = picks["dp"][1]
    paths = list(dag.enumerate_paths())
    if best.score != min(path.score for path in paths):
        raise AssertionError("frontier DP missed the exhaustive minimum")
    picks["private"] = private, private.solve()
    same = private.initial
    for choice in best.choices:
        same = private.extend(same, choice)
    picks["unshared"] = private, same
    return picks, len(paths)


def freeze(args):
    jobs = {}
    experiment = dict(rounds=args.rounds, input_seed=741, order_seed=21000, workloads={},
                      calibration=sha256(args.additions.read_bytes()).hexdigest())
    for name, source, reserve in workloads(args.model):
        widths = (2, 3, 4) if source["features"] == 8 else (4, 8, 11, 13)
        profile = calibration(args.base, args.additions, len(source["input"]))
        picks, count = select(source, profile, reserve, widths)
        choices = {k: dict(path=p.label(), score_ns=p.score, share=d.share, levels=p.levels,
                           offsets=sorted(p.offsets)) for k, (d, p) in picks.items()}
        experiment["workloads"][name] = dict(widths=widths, reserve=reserve, choices=choices,
                                              feasible=count)
        jobs[name] = picks
        print(name, count, "paths", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump(experiment, stream, indent=2)
        stream.write("\n")
    return experiment, jobs


def isolated_size(params):
    import openfhe as fhe
    slots, depth, *keys = params
    if not keys:
        return 0
    client = Client(slots, depth)
    client.cc.EvalRotateKeyGen(client.keys.secretKey, keys)
    return len(fhe.SerializeEvalAutomorphismKeyString(fhe.BINARY, client.keys.publicKey.GetKeyTag()))


def key_size(context, offsets):
    args = [context.slots, context.depth, *sorted(offsets)]
    return int(subprocess.check_output([sys.executable, "-m", "benchmarks.dag", "--keys",
                                        *map(str, args)], text=True))


def measure(name, picks, experiment):
    dag = picks["dp"][0]
    context = dag.context
    client = Client(context.slots, context.depth)
    x = np.random.default_rng(experiment["input_seed"]).uniform(-0.1, 0.1, (dag.n, dag.batch))
    packed = np.tile(x.ravel(), 4)
    ct = client.encrypt(packed)
    values = [x]
    for op, *args in dag.nodes:
        a = values[args[0]]
        if isinstance(op, str):
            y = a*a if op == "square" else a+values[args[1]]
        else:
            y = op @ a
        values.append(y)
    ref = tuple(np.tile(values[i].ravel(), 4) for i in dag.outputs)
    trusted, configs, samples = None, [], []
    runners, sizes, compiled = {}, {}, {}
    for policy, (d, p) in picks.items():
        alias = d.share, p.choices
        if alias in compiled:
            configs.append(compiled[alias] | dict(policy=policy))
            continue
        plan = d.compile(p)
        if trusted is not None and trusted != plan.source_id:
            raise AssertionError("source digest mismatch")
        trusted = plan.source_id
        np.testing.assert_array_equal(plan.pack(x), packed)
        np.testing.assert_allclose(plan.reference(x), ref, atol=1e-12, rtol=0)
        pid = plan.program_id
        if pid not in runners:
            runners[pid] = CheckedRunner(plan, client)
        warm = runners[pid](ct)
        for r, level in zip((0, *plan.ends), p.levels, strict=True):
            if (warm.steps[r].level != level or
                    not isclose(warm.steps[r].scale, context.scales[level], rel_tol=1e-12)):
                raise ValueError("actual boundaries differ from calibration")
        counts = plan.graph.counts()
        if counts.offsets not in sizes:
            sizes[counts.offsets] = key_size(context, counts.offsets)
        row = dict(name=name, policy=policy, source=trusted, program=pid, witness=plan.witness_id,
                   predicted_ns=p.score, rotations=counts.rotations, fast=sum(s.fast for s in warm.steps),
                   offsets=len(counts.offsets), rotation_key_bytes=sizes[counts.offsets],
                   products=counts.products, masks=counts.masks, peak_live=counts.peak_live,
                   level=counts.depth, ops=len(plan.graph.ops), warmup_error=check_final(client, warm, ref))
        compiled[alias] = row
        configs.append(row)
        del warm, plan
    print(name, len(runners), "programs", flush=True)
    rng = random.Random(experiment["order_seed"])
    for pair in range(experiment["rounds"]):
        order = list(runners)
        rng.shuffle(order)
        for position, pid in enumerate(order):
            start = perf_counter_ns()
            result = runners[pid](ct)
            elapsed = perf_counter_ns()-start
            samples.append(dict(name=name, pair=pair, position=position, program=pid,
                                elapsed_ns=elapsed, max_abs=check_final(client, result, ref)))
            del result
    for row in configs:
        t = [s["elapsed_ns"] for s in samples if s["program"] == row["program"]]
        row["median_ns"] = median(t)
    print(name, [(r["policy"], round(r["median_ns"]/1e6, 2)) for r in configs], flush=True)
    return configs, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", type=int, nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--base", type=Path, default=Path("results/phase20/calibration.json"))
    parser.add_argument("--additions", type=Path, default=Path("results/phase21/additions.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    if args.keys:
        print(isolated_size(args.keys))
        return
    if not args.output or args.rounds < 1:
        parser.error("new output directory and positive rounds required")
    experiment, jobs = freeze(args)
    plans, samples = [], []
    for name, picks in jobs.items():
        rows, times = measure(name, picks, experiment)
        plans.extend(rows)
        samples.extend(times)
    write_csv(args.output / "strategies.csv", plans)
    write_csv(args.output / "samples.csv", samples)


if __name__ == "__main__":
    main()
