"""Paired CPU measurements. Timings and traced allocations are separate runs."""

import argparse
import gc
import json
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns
import tracemalloc

from slotopt.replay import load
from .cases import CFG, DATA, inventory
from .diagnose import check, exact
from .study import controls, evidence, output_csv


def oracle(case):
    want, got = exact(case)
    return "EQUAL" if want == got else "CHANGED"


def measure(group, name, case, rng):
    config = CFG["timing"]
    budget = CFG["stress_budget"] if group in ("zero", "siblings") else CFG["budget"]
    methods = {"polynomial": lambda: oracle(case),
               "paths": lambda: check(case, budget=budget).status,
               "memo": lambda: check(case, strategy="memo", budget=budget).status}
    expected, times = {}, {k: [] for k in methods}
    for label, fn in methods.items():
        for _ in range(config["warmup"]):
            expected[label] = fn()
        if expected[label] != ("EQUAL" if label == "polynomial" else "ACCEPT"):
            if (label, group, expected[label]) != ("paths", "zero", "UNKNOWN"):
                raise AssertionError((name, label, expected[label]))
    labels = list(methods)
    for _ in range(config["rounds"]):
        rng.shuffle(labels)
        for label in labels:
            start = perf_counter_ns()
            result = methods[label]()
            times[label].append(perf_counter_ns()-start)
            if result != expected[label]:
                raise AssertionError("unstable verdict")
    for label, fn in methods.items():
        tracemalloc.start()
        try:
            status = fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if status != expected[label]:
            raise AssertionError("unstable verdict")
        yield dict(group=group, name=name, method=label, status=status, budget=budget,
                   witness_bytes=evidence(case), median_ns=median(times[label]), peak_bytes=peak,
                   **{"ns_"+str(i): t for i, t in enumerate(times[label])})


def profile(capture):
    rng = random.Random(CFG["timing"]["seed"])
    rows = []
    for g, n, c, _ in inventory(capture):
        if c:
            rows.extend(measure(g, n, c, rng))
    for g, n, c in controls():
        rows.extend(measure(g, n, c, rng))
    return rows


def summarize(rows):
    data = {}
    for group in sorted(set(r["group"] for r in rows)):
        members = [r for r in rows if r["group"] == group]
        by_method = {}
        for label in ("polynomial", "paths", "memo"):
            done = [r for r in members if r["method"] == label and r["status"] != "UNKNOWN"]
            by_method[label] = dict(completed=len(done),
                                    median_ns=median(r["median_ns"] for r in done),
                                    median_peak_bytes=median(r["peak_bytes"] for r in done))
        data[group] = by_method
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--capture", type=Path, default=DATA/"rotom.json")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    gc.collect()
    rows = profile(load(args.capture))
    output_csv(args.dest/"times.csv", rows)
    summary = dict(settings=CFG["timing"], python=platform.python_version(),
                   platform=platform.system()+" "+platform.machine(), groups=summarize(rows))
    (args.dest/"summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(len(rows), "case-method pairs")
