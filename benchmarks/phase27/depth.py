"""Exploratory sensitivity to deployment depth, outside the locked comparison."""
import argparse
from hashlib import sha256
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns as clock

import numpy as np
import openfhe as fhe

from benchmarks.phase26.study import output_csv
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from .analysis import pairs, paired, verdict
from .design import DATA, P, H, frame
from .online import frozen
from .report import read


def experiment(record, name, i, rep):
    pool = {tuple(item["ids"]):item["case"] for item in record["pool"]}
    plans = {}
    for key in ("seed", "J"):
        ids = tuple(record["policies"][key]["ids"])
        plan = VerifiedPlan.from_case(pool[ids], budget=H["budget"])
        if plan.ids != ids:
            raise ValueError("incorrect snapshot")
        plans[key] = plan
    seed, opt = plans["seed"], plans["J"]
    if (seed.graph.counts().depth, opt.graph.counts().depth) != (3, 2):
        raise ValueError("unexpected depth")
    inputs = np.random.default_rng(H["seed"]+30000+i)
    rng = random.Random(H["seed"]+30000+rep*10000+i)
    order = ["seed3","J3","J2"]
    depth_order = [3,2]
    rng.shuffle(depth_order)
    clients, runners, setup, rows = {}, {}, [], []
    for d in depth_order:
        t = clock()
        client = clients[d] = Client(seed.graph.width, d)
        client.ensure_keys(opt.graph)
        elapsed = clock()-t
        tag = client.keys.publicKey.GetKeyTag()
        size = len(fhe.SerializeEvalAutomorphismKeyString(fhe.BINARY, tag))
        size += len(fhe.SerializeEvalMultKeyString(fhe.BINARY, tag))
        setup.append(dict(name=name, depth=d, context_keys_ns=elapsed,
                          ring=client.cc.GetRingDimension(), eval_key_bytes=size))
    for key in order:
        runners[key] = CheckedRunner(plans[key[:-1]], clients[int(key[-1])])
    for pair in range(-1, H["paired_rounds"]):
        x = inputs.uniform(-P["bound"], P["bound"], seed.shape)
        want = seed.reference(x)
        payload = seed.pack(x)
        ciphertexts = {d:clients[d].encrypt(payload) for d in depth_order}
        rng.shuffle(order)
        for position, key in enumerate(order):
            d = int(key[-1])
            runner, ct = runners[key], ciphertexts[d]
            t = clock()
            result = runner(ct, hoist=True)
            elapsed = clock()-t
            if result.ids != plans[key[:-1]].ids:
                raise ValueError("wrong execution")
            error = check_final(clients[d], result, want, H["tolerance"])
            if pair >= 0:
                rows.append(dict(name=name, program=key, input_id=sha256(x.tobytes()).hexdigest(),
                                 pair=pair, position=position, elapsed_ns=elapsed, max_abs=error))
            del result
    return setup, rows


def compare(one, two):
    output = []
    for i, name in enumerate(frozen(DATA/"first")):
        times = []
        for run in (one, two):
            rows = [r for r in run if r["name"] == name]
            times.append(pairs(rows, ["seed3","J3","J2"], range(H["paired_rounds"])))
        if times[0][1] != times[1][1]:
            raise ValueError("different inputs")
        for a,b in [("seed3","J3"), ("seed3","J2"), ("J3","J2")]:
            intervals = []
            row = dict(name=name, baseline=a, alternative=b)
            for rep, (values, _) in enumerate(times):
                ds = paired(values[a], values[b], H["seed"]+30000+rep*10000+i)
                intervals.append(ds)
                row.update({f"{k}_{rep}":v for k,v in zip(
                    ["base_ns","alternative_ns","paired_ns","lo_ns","hi_ns","fraction"],
                    [median(values[a]),median(values[b]),*ds,ds[0]/median(values[a])], strict=True)})
            row["result"] = verdict(False, intervals)
            output.append(row)
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--repeat", type=int, choices=(0,1))
    args = ap.parse_args()
    if args.repeat is None:
        samples = [read(args.dest/f"samples-{r}.csv") for r in (0,1)]
        output_csv(args.dest/"comparison.csv", compare(*samples))
    else:
        args.dest.mkdir(exist_ok=True)
        source = DATA/("first" if not args.repeat else "repeat")
        records = frozen(source)
        setup, observations = [], []
        for i, row in enumerate(frame()):
            key = row["id"]
            if key in records:
                keys, measurements = experiment(records[key], key, i, args.repeat)
                setup.extend(keys)
                observations.extend(measurements)
        output_csv(args.dest/f"setup-{args.repeat}.csv", setup)
        output_csv(args.dest/f"samples-{args.repeat}.csv", observations)
        print(len(observations), "checked depth-sensitivity observations")
