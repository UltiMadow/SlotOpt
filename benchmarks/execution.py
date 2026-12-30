"""Paired checked CKKS execution of identical FFN specifications."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import numpy as np

from examples.ffn_layout_probe import load_ffn
from examples.validation_cases import ffn, fixture
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner


def cost(n, blocks, split, b):
    """Score the closed family, breaking rotation ties by fewer giant steps."""
    giants = (n-1)//b
    layers = blocks+1 if split else 2
    folds = 2*blocks if split else 2
    return (layers*(b-1+giants)+folds, layers*giants, layers*n)


def choose(n, blocks):
    return min(((split, b) for split in (False, True) for b in range(1, n+1)),
               key=lambda args: cost(n, blocks, *args))


def compare(w, u, batch, hand, rounds, blocks):
    n = w.shape[1]
    w, u = w[:n*blocks], u[:, :n*blocks]
    strategies = {"packed": (False, hand), "split": (True, hand), "selected": choose(n, blocks)}
    x = np.random.default_rng(741).uniform(-0.1, 0.1, (n, batch))
    ref = (np.tile((u @ ((w @ x)**2)).ravel(), 4),)
    client = Client(4*n*batch, depth=4)
    # The reference input is independent of the exporter's declared layout.
    packed = np.tile(x.ravel(), 4)
    ct = client.encrypt(packed)
    runners, configs, rows = {}, [], []
    trusted = None
    for name, (split, b) in strategies.items():
        start = perf_counter()
        plan = VerifiedPlan.from_case(ffn(w, u, batch, b, split=split), budget=60_000_000,
                                      expected_source=trusted)
        trusted = plan.source_id
        np.testing.assert_array_equal(plan.pack(x), packed)
        np.testing.assert_allclose(plan.reference(x), ref, rtol=0, atol=1e-12)
        counts = plan.graph.counts()
        rotations, _, products = cost(n, blocks, split, b)
        if (counts.rotations, counts.products, counts.squares) != (rotations, products, 1):
            raise AssertionError("cost table disagrees with checked graph")
        runners[name] = CheckedRunner(plan, client)
        setup = perf_counter()-start
        warmup = runners[name](ct)
        error = check_final(client, warmup, ref)
        levels = [warmup.steps[r].level for r in (0, *plan.ends)]
        configs.append(dict(n=n, batch=batch, blocks=blocks, strategy=name, split=int(split),
                            baby=b, context_depth=client.depth, levels="/".join(map(str, levels)),
                            rotations=rotations, fast=sum(s.fast for s in warmup.steps),
                            products=products, masks=counts.masks, squares=counts.squares,
                            instructions=len(plan.graph.ops), verify_work=plan.work,
                            setup_seconds=f"{setup:.6f}", warmup_error=error,
                            source=trusted, program=plan.program_id, witness=plan.witness_id))
        del plan, warmup
        print("prepared", n, blocks, name, b, levels, round(setup, 2), flush=True)
    rng = random.Random(1900+blocks)
    for pair in range(rounds):
        order = list(runners)
        rng.shuffle(order)
        for position, name in enumerate(order):
            start = perf_counter()
            result = runners[name](ct, hoist=True)
            elapsed = (perf_counter()-start)*1000
            error = check_final(client, result, ref)
            rows.append(dict(n=n, batch=batch, blocks=blocks, pair=pair, position=position,
                             strategy=name, elapsed_ms=f"{elapsed:.6f}", max_abs=error,
                             level=result.steps[result.registers[0]].level))
            del result
    for name in runners:
        values = [float(r["elapsed_ms"]) for r in rows if r["strategy"] == name]
        print("median ms", n, blocks, name, round(median(values), 3), flush=True)
    return configs, rows


def stress():
    """Keep a numerically failing, structurally valid example in the report."""
    plan = VerifiedPlan.from_case(fixture(n=8, blocks=4, batch=2, baby=2))
    rows = []
    for depth in (3, 4):
        client = Client(64, depth)
        runner = CheckedRunner(plan, client)
        for bound in (1e-3, 1e-4, 1e-5):
            x = np.random.default_rng(4).uniform(-bound, bound, plan.shape)
            ref, = plan.reference(x)
            ct = client.encrypt(plan.pack(x))
            for hoist in (False, True):
                result = runner(ct, hoist=hoist)
                y = client.decode(result.outputs[0])
                error = np.max(np.abs(y-ref))
                rows.append(dict(depth=depth, bound=bound, hoist=int(hoist),
                                 output_level=result.steps[-1].level,
                                 max_reference=np.max(np.abs(ref)), max_abs=error,
                                 within_tolerance=int(error <= 1e-6), program=plan.program_id))
    return rows


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="pinned 128-wide checkpoint")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive number of rounds required")
    if args.model:
        w, u = load_ffn(args.model)
        batch, b = 8, 11
    else:
        rng = np.random.default_rng(1901)
        w, u = rng.uniform(-1, 1, (32, 8)), rng.uniform(-1, 1, (8, 32))
        batch, b = 2, 3
    args.output.mkdir(parents=True, exist_ok=False)
    configs, results = [], []
    for blocks in (4, 3):
        plans, samples = compare(w, u, batch, b, args.rounds, blocks)
        configs.extend(plans)
        results.extend(samples)
    save(args.output / "plans.csv", configs)
    save(args.output / "samples.csv", results)
    save(args.output / "range.csv", stress())


if __name__ == "__main__":
    main()
