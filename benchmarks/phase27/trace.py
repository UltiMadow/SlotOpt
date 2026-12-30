"""Post-hoc local diagnostic. Never supplies timings to the primary comparison."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
from time import perf_counter_ns as clock

import numpy as np

from benchmarks.phase26.study import output_csv
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from .design import DATA, H, P, frame
from .online import frozen


class Monitor:
    """Time evaluator calls only, including rotation precomputation."""
    def __init__(self, backend):
        self.backend = backend
        self.cc, self.encode = backend.cc, backend.encode
        self.events = []

    def __getattr__(self, key):
        if key not in {"precompute", "fast_rotate", "rotate", "square", "mul", "add"}:
            raise AttributeError(key)
        op = getattr(self.backend, key)

        def timed(x, *args):
            before = x.GetLevel()
            start = clock()
            value = op(x, *args)
            elapsed = clock()-start
            self.events.append((key, before, elapsed))
            return value

        return timed


def profile(name, index, record):
    by_id = {tuple(p["ids"]):p["case"] for p in record["pool"]}
    plans = {}
    for key in ("seed", "J"):
        ids = tuple(record["policies"][key]["ids"])
        plan = VerifiedPlan.from_case(by_id[ids], budget=H["budget"])
        if plan.ids != ids:
            raise ValueError("bad trace binding")
        plans[key] = plan
    base = plans["seed"]
    client = Client(base.graph.width, H["depth"])
    monitor = client.evaluator = Monitor(client.evaluator)
    runners = {k:CheckedRunner(v, client) for k, v in plans.items()}
    order = list(runners)
    rng = random.Random(H["seed"]+index+20000)
    inputs = np.random.default_rng(H["seed"]+index+20000)
    for i in range(-1, H["paired_rounds"]):
        x = inputs.uniform(-P["bound"], P["bound"], base.shape)
        ct = client.encrypt(base.pack(x))
        exp = base.reference(x)
        rng.shuffle(order)
        for key in order:
            monitor.events.clear()
            run = runners[key](ct, hoist=True)
            error = check_final(client, run, exp, H["tolerance"])
            if i == -1:
                continue
            by_op = defaultdict(list)
            for op, level, ns in monitor.events:
                by_op[op, level].append(ns)
            if sum(len(t) for (op, _), t in by_op.items() if op != "precompute") != len(run.steps)-1:
                raise ValueError("missing operation")
            for (op, level), series in sorted(by_op.items()):
                yield dict(name=name, policy=key, pair=i, op=op, input_level=level,
                           calls=len(series), elapsed_ns=sum(series), max_abs=error)
            del run


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    decisions = frozen(DATA/"first")
    rows = []
    for i, case in enumerate(frame()):
        name = case["id"]
        if name in decisions:
            rows.extend(profile(name, i, decisions[name]))
    output_csv(args.dest, rows)
    print(len(rows), "operation groups")
