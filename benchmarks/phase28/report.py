"""Paired differences, prediction quality and one-time plus online costs."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median

import numpy as np

from slotopt.replay import load
from .calibrate import ROOT, SPEC, save
from .design import checksum
from .freeze import selection
from .online import identity


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(a, b, seed):
    delta = np.array([x-y for x,y in zip(a,b,strict=True)])
    if len(delta) != SPEC["rounds"]:
        raise ValueError("missing paired rounds")
    if not delta.any():
        return 0,0,0
    draw = np.random.default_rng(seed).choice(delta, (SPEC["bootstrap"],len(delta)))
    lo, hi = np.quantile(np.median(draw, axis=1), [.025,.975])
    return int(np.median(delta)), float(lo), float(hi)


def classify(same, intervals):
    if len(intervals) != 2:
        raise ValueError("both repeats required")
    if same:
        if any(any(x) for x in intervals):
            raise ValueError("aliases timed inconsistently")
        return "same"
    if all(x[1] > 0 for x in intervals):
        return "win"
    if all(x[2] < 0 for x in intervals):
        return "loss"
    return "uncertain"


def paired(rows, keys):
    values = {k:[] for k in keys}
    if len(rows) != len(keys)*(SPEC["rounds"]+1):
        raise ValueError("incomplete measurements")
    inputs = []
    for i in range(-1,SPEC["rounds"]):
        sample = [r for r in rows if r["pair"] == i]
        if ({r["key"] for r in sample} != keys or len({r["input_id"] for r in sample}) != 1
                or sorted(r["position"] for r in sample) != list(range(len(keys)))):
            raise ValueError("mismatched pair")
        inputs.append(sample[0]["input_id"])
        for r in sample:
            if not 0 <= r["max_abs"] <= SPEC["tolerance"] or r["elapsed_ns"] <= 0:
                raise ValueError("missing or incorrect result")
            if i >= 0:
                values[r["key"]].append(r["elapsed_ns"])
    if len(set(inputs)) != len(inputs):
        raise ValueError("repeated inputs")
    return values, inputs


def representative(rows, count, fields):
    if sorted(r["trial"] for r in rows) != list(range(count)) or any(
            r["total_ns"] != sum(r[j] for j in fields) for r in rows):
        raise ValueError("broken preparation ledger")
    return sorted(rows, key=lambda r:r["total_ns"])[count//2]


def costs(name, policies, raw, times, rep):
    result = {}
    for k, meta in policies.items():
        key = identity(meta)
        plan = representative([r for r in raw["planning"] if r["policy"] == k],
                              SPEC["compile_repeats"], ("search_lower_ns","verify_bind_ns"))
        setup = representative([r for r in raw["setup"] if r["key"] == key],
                               SPEC["setup_repeats"], ("context_ns","keys_ns","prepare_ns"))
        once = plan["total_ns"]+setup["total_ns"]
        c = meta["counts"]
        online = median(times[key])
        row = dict(name=name, repeat=rep, policy=k, key=key, depth=meta["depth"],
                   required=c["depth"], offsets=len(c["offsets"]), masks=c["masks"],
                   rotations=c["rotations"], products=c["products"], peak_live=c["peak_live"],
                   predicted_ns=meta["predicted"]["online_ns"],
                   predicted_backend_ns=meta["predicted"]["setup_ns"],
                   search_lower_ns=plan["search_lower_ns"], verify_bind_ns=plan["verify_bind_ns"],
                   context_ns=setup["context_ns"], keys_ns=setup["keys_ns"],
                   prepare_ns=setup["prepare_ns"], backend_ns=setup["total_ns"],
                   setup_ns=once, q25_ns=float(np.quantile(times[key],.25)), online_ns=online,
                   q75_ns=float(np.quantile(times[key],.75)))
        for n in SPEC["R"]:
            row[f"total{n}_ns"] = once+n*online
        result[k] = row
    return result


def compare(name, index, policies, runs):
    for a,b in [SPEC["primary"], ("fixed","joint100"), ("shallow","joint100"),
                ("canonical","joint100"), ("joint100","joint1"), ("fixed","post")]:
        calls = 1 if b == "joint1" else 100
        row = dict(name=name, baseline=a, candidate=b, calls=calls)
        intervals = []
        for rep, (times, ledger) in enumerate(runs):
            left,right = (times[identity(policies[k])] for k in (a,b))
            point, lo, hi = interval(left,right,SPEC["seed"]+index+1000*rep)
            intervals.append((point,lo,hi))
            delta = ledger[a]["setup_ns"]-ledger[b]["setup_ns"]
            fields = dict(paired_ns=point, lo_ns=lo, hi_ns=hi, fraction=point/median(left),
                          setup_saved_ns=delta, service_saved_ns=delta+calls*point,
                          service_fraction=(delta+calls*point)/ledger[a][f"total{calls}_ns"])
            row.update({f"{k}_{rep}":v for k,v in fields.items()})
        row["online"] = classify(identity(policies[a]) == identity(policies[b]), intervals)
        yield row


def report(first, repeat, dest):
    _, records = selection()
    outputs = [[],[]]
    observed = []
    comparisons = []
    for rep, folder in enumerate((first,repeat)):
        run = load(folder/"run.json")
        if (run["repeat"] != rep or run["selection"] != checksum(ROOT/"selection.json")
                or run["status"] != dict.fromkeys(records, "OK")):
            raise ValueError("missing, failed or inconsistent run")
    for index, (name, rec) in enumerate(records.items()):
        policies = rec["policies"]
        keys = {identity(m) for m in policies.values()}
        runs, fingerprints = [], []
        for rep,folder in enumerate((first,repeat)):
            raw = load(folder/(name+".json"))
            if raw["name"] != name or raw["status"] != "OK":
                raise ValueError("wrong graph")
            times, inputs = paired(raw["samples"], keys)
            ledger = costs(name, policies, raw, times, rep)
            outputs[rep].extend(ledger.values())
            observed.extend(r["max_abs"] for r in raw["samples"] if r["pair"] >= 0)
            runs.append((times,ledger))
            fingerprints.append(inputs)
        if fingerprints[0] != fingerprints[1]:
            raise ValueError("changed paired inputs")
        comparisons.extend(compare(name, index, policies, runs))
    summary = dict(samples=len(observed), max_abs=max(observed), comparisons={}, quality=[])
    for key in dict.fromkeys((r["baseline"],r["candidate"]) for r in comparisons):
        data = [r for r in comparisons if (r["baseline"],r["candidate"]) == key]
        summary["comparisons"][" vs ".join(key)] = dict(
            online=dict(Counter(r["online"] for r in data)),
            median_savings=[median(r[f"fraction_{i}"] for r in data) for i in (0,1)],
            service_savings=[median(r[f"service_fraction_{i}"] for r in data) for i in (0,1)])
    for rows in outputs:
        unique = {(r["name"],r["key"]):r for r in rows}.values()
        quality = {}
        for k in ("online","backend"):
            target = "predicted_ns" if k == "online" else "predicted_backend_ns"
            errors = [abs(r[target]/r[k+"_ns"]-1) for r in unique]
            quality[k+"_median_ape"] = median(errors)
            quality[k+"_p90_ape"] = float(np.quantile(errors,.9))
        for n in SPEC["R"]:
            regret = []
            for name in records:
                options = [r for r in rows if r["name"] == name]
                k = f"total{n}_ns"
                chosen = next(r[k] for r in options if r["policy"] == f"joint{n}")
                regret.append(chosen/min(r[k] for r in options)-1)
            quality[f"R{n}_median_regret"] = median(regret)
            quality[f"R{n}_max_regret"] = max(regret)
        summary["quality"].append(quality)
    dest.mkdir(parents=True, exist_ok=False)
    table(dest/"costs.csv", outputs[0]+outputs[1])
    table(dest/"paired.csv", comparisons)
    table(dest/"phase27.csv", load(ROOT/"selection.json")["diagnostic"])
    save(dest/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--first", type=Path, default=ROOT/"first")
    ap.add_argument("--repeat", type=Path, default=ROOT/"repeat")
    args = ap.parse_args()
    report(args.first,args.repeat,args.dest)
