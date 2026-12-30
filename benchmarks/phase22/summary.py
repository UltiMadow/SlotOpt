"""Aggregate one paired experiment and verify the raw coverage."""

import argparse
import csv
from pathlib import Path
import random
import shutil

import numpy as np

from benchmarks.chain import write_csv
from slotopt.replay import load

from .design import CONFIG, PROTOCOL, digest


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(test, detail):
    if not test:
        raise ValueError(detail)


def intervals(differences, rng):
    # Resample entire rounds. Shuffled execution positions stay paired.
    draws = rng.integers(len(differences), size=(CONFIG["replicates"], len(differences)))
    return np.quantile(np.median(differences[draws], axis=1), [.025, .975])


def aggregate(root):
    exp = load(root / "selection.json")
    status = load(root / "status.json")
    require(exp["protocol"] == digest(PROTOCOL) and
            digest(root / "selection.json") == status["selection"], "wrong freeze")
    require(status["status"] == {k: "OK" for k in CONFIG["cases"]}, "incomplete pool")
    require(list(exp["cases"]) == CONFIG["cases"], "workload list changed")
    runs, warm, cuts = (read(root / (k+".csv")) for k in ("samples", "warmup", "layers"))
    for data in runs, warm, cuts:
        require({r["name"] for r in data} == set(CONFIG["cases"]), "coverage")
    results, pairs, effects = [], [], []
    boot = np.random.default_rng(CONFIG["bootstrap"])
    for i, (name, group) in enumerate(exp["cases"].items()):
        control = "demand" if "demand" in group else "dp"
        require(len({r["source"] for r in group.values()}) == 1, "different sources")
        programs = list(dict.fromkeys(r["program"] for r in group.values()))
        samples = [r for r in runs if r["name"] == name]
        setups = [r for r in warm if r["name"] == name]
        layers = [r for r in cuts if r["name"] == name]
        require([r["program"] for r in setups] == programs, "missing warmup")
        require({r["program"] for r in layers} == set(programs), "missing diagnostic")
        rng = random.Random(CONFIG["order"]+i)
        values = {p: [] for p in programs}
        inputs = set()
        require(len(samples) == CONFIG["rounds"]*len(programs), "missing samples")
        for j in range(CONFIG["rounds"]):
            order = programs.copy()
            rng.shuffle(order)
            run = [r for r in samples if int(r["pair"]) == j]
            require([(int(r["position"]), r["program"]) for r in run] ==
                    list(enumerate(order)), "order mismatch")
            require(len({r["input_id"] for r in run}) == 1, "different inputs in pair")
            inputs.add(run[0]["input_id"])
            for r in run:
                require(int(r["elapsed_ns"]) > 0 and 0 <= float(r["max_abs"]) <= CONFIG["tolerance"],
                        "bad online sample")
                values[r["program"]].append(int(r["elapsed_ns"]))
        require(len(inputs) == CONFIG["rounds"], "repeated input")
        by_policy = {}
        for policy, row in group.items():
            pid = row["program"]
            setup = next(w for w in setups if w["program"] == pid)
            boundaries = [c for c in layers if c["program"] == pid]
            require(0 <= float(setup["error"]) <= CONFIG["tolerance"], "warmup")
            require([int(c["node"]) for c in boundaries] == list(range(1, len(row["cuts"])+1))
                    and [int(c["free"]) for c in boundaries] == row["free"], "missing boundary")
            for cut in boundaries:
                require(int(cut["promised"])+int(cut["free"]) == row["slots"]
                        and 0 <= float(cut["max_abs"]) <= CONFIG["tolerance"], "diagnostic")
            ns = by_policy[policy] = np.asarray(values[pid], dtype=np.int64)
            q1, median, q3 = np.quantile(ns, [.25, .5, .75])/1e6
            counts = row["counts"]
            results.append(dict(name=name, policy=policy, program=pid, q1_ms=q1, median_ms=median,
                                q3_ms=q3, compile_ms=row["compile_ns"]/1e6,
                                check_bind_ms=row["check_bind_ns"]/1e6, checked_as=row["checked_as"],
                                predicted_ms=row["cost_ns"]/1e6, work=row["work"],
                                products=counts["products"], masks=counts["masks"],
                                rotations=counts["rotations"], offsets=len(counts["offsets"]),
                                key_bytes=int(setup["key_bytes"]), peak_live=counts["peak_live"],
                                depth=counts["depth"]))
        chosen = by_policy[control]
        for other, before in by_policy.items():
            if other == control:
                continue
            delta = before-chosen
            for j, d in enumerate(delta):
                pairs.append(dict(name=name, selected=control, baseline=other, pair=j,
                                  saving_ns=int(d)))
            lo, hi = intervals(delta, boot)
            effects.append(dict(name=name, selected=control, baseline=other,
                                identical=int(group[control]["program"] == group[other]["program"]),
                                pct=round(100*(1-np.median(chosen)/np.median(before)), 4),
                                wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                                paired_median_ms=float(np.median(delta))/1e6,
                                low_ms=lo/1e6, high_ms=hi/1e6))
    return {"policies": results, "pairs": pairs, "contrasts": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("online", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for path in (args.pool/"selection.json", args.online/"status.json"):
        shutil.copyfile(path, args.output/path.name)
    for k in ("samples", "layers", "warmup"):
        rows = [row for name in CONFIG["cases"] for row in read(args.online/f"{name}-{k}.csv")]
        write_csv(args.output/(k+".csv"), rows)
    for k, data in aggregate(args.output).items():
        write_csv(args.output/(k+".csv"), data)


if __name__ == "__main__":
    main()
