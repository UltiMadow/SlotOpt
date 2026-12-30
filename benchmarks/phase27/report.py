"""Rebuild derived tables from two complete paired runs without executing CKKS."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.phase26.study import output_csv
from slotopt.replay import load
from .analysis import break_even, deletion_oracle, middle, paired, pairs, verdict
from .audit import attempts
from .design import DATA, H, P, file_id, frame, save
from .online import SELECTED, frozen


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_trials(rows, count):
    if sorted(int(r["trial"]) for r in rows) != list(range(count)):
        raise ValueError("missing or repeated setup measurement")


def collect(root, rep, decisions):
    folder = root/"online"
    run = load(folder/"run.json")
    status = run["status"]
    if (run["repeat"] != rep or run["selected"] != SELECTED or run["threads"] != "1"
            or [r["name"] for r in status] != [r["id"] for r in frame()]
            or any(r["status"] != ("OK" if r["name"] in decisions else "INELIGIBLE")
                   for r in status)):
        raise ValueError("run mismatch or failure")
    groups = {r["name"]:dict(evidence_ns=r["evidence_ns"]) for r in status if r["status"] == "OK"}
    for field in ("keys", "certificates", "prepare", "planning", "samples", "layers", "warm"):
        for r in read(folder/(field+".csv")):
            groups[r["name"]].setdefault(field, []).append(r)
    lines = [json.loads(s) for s in (root/"compile.jsonl").read_text().splitlines()]
    idx = {(r["id"], r["form"]): r["trials"] for r in lines}
    if list(idx) != [(row["id"], a["form"]) for row, log in attempts(root) for a in log]:
        raise ValueError("compilation order differs")
    for name, g in groups.items():
        record = decisions[name]
        failed = 0
        for (case, form), seq in idx.items():
            if case == name:
                if seq and "import_ns" in seq[0]:
                    if len(seq) != P["compile_repeats"]:
                        raise ValueError("missing compile measurements")
                    g["compile"] = seq
                    g["fallback_ns"] = failed
                    break
                failed += sum(t["elapsed_ns"] for t in seq)
        ids = {v["ids"][1] for v in record["policies"].values()}
        pairs(g["warm"], ids, range(-P["warmups"], 0))
        g["elapsed"], g["inputs"] = pairs(g["samples"], ids, range(H["paired_rounds"]))
        cuts = {(s["ids"][1], s["ids"][2]): s["case"][2]["blocks"] for s in record["pool"]}
        expected = Counter((p, w, i) for (p, w), blocks in cuts.items()
                           for i in range(1, len(blocks)+1))
        if Counter((r["program"], r["witness"], int(r["node"])) for r in g["layers"]) != expected:
            raise ValueError("missing boundary check")
        for r in g["layers"]:
            slots = cuts[r["program"], r["witness"]][int(r["node"])-1]["slots"]
            if (int(r["free"]) != slots.count("any") or int(r["promised"])+int(r["free"]) != len(slots)
                    or not 0 <= float(r["max_abs"]) <= H["tolerance"]):
                raise ValueError("bad layer")
        check_trials(g["keys"], P["key_repeats"])
        expected = Counter((p, w, m) for (p, w) in cuts for m in ("memo", "paths", "polynomial"))
        if (Counter((r["program"], r["witness"], r["method"]) for r in g["certificates"]) != expected
                or any(r["status"] != ("EQUAL" if r["method"] == "polynomial" else "ACCEPT")
                       for r in g["certificates"])):
            raise ValueError("invalid certificate measurements")
    return groups


def deployments(name, rep, g, record):
    rows = {}
    setup = {key: middle(g["compile"], key) for key in ("compile_ns", "import_ns")}
    setup.update(evidence_ns=g["evidence_ns"])
    setup.update({key: middle(g["keys"], key) for key in ("context_pair_ns", "eval_keys_ns")})
    for policy in [*P["strategies"], "all-policies"]:
        option = record["policies"]["J" if policy == "all-policies" else policy]
        _, pid, wid = option["ids"]
        planning = [r for r in g["planning"] if r["policy"] == policy]
        prepare = [r for r in g["prepare"] if r["program"] == pid]
        for series in (planning, prepare):
            check_trials(series, P["validator_repeats"])
        plan = sorted(
            planning, key=lambda r: int(r["total_ns"]))[len(planning)//2]
        total, prep = int(plan["total_ns"]), middle(prepare, "prepare_ns")
        if policy != "all-policies" and total != int(plan["search_ns"])+int(plan["verify_bind_ns"]):
            raise ValueError("double-counted or missing planning cost")
        once = sum(setup.values())+total+prep
        times = g["elapsed"][pid]
        online = median(times)
        counts = {k:v for k,v in option["counts"].items() if k != "offsets"}
        row = dict(name=name, repeat=rep, policy=policy, program=pid, witness=wid,
                   **counts, **setup, prior_failed_ns=g["fallback_ns"], planning_ns=total,
                   search_ns=plan["search_ns"], verify_bind_ns=plan["verify_bind_ns"],
                   checks=plan["checks"], prepare_ns=prep, setup_ns=once,
                   q25_ns=np.quantile(times, .25), online_ns=online, q75_ns=np.quantile(times, .75))
        for k in ("rotation_bytes", "mult_bytes", "distinct_offsets", "ring"):
            row[k] = middle(g["keys"], k)
        for r in g["certificates"]:
            if r["program"] == pid and r["witness"] == wid:
                row[r["method"]+"_ns"] = int(r["median_ns"])
                row[r["method"]+"_peak_bytes"] = int(r["peak_bytes"])
                row["witness_bytes"] = int(r["witness_bytes"])
        row.update({f"R{n}_ns": once+n*online for n in P["amortize"]})
        rows[policy] = row
    return rows


def compare(name, i, record, runs, costs):
    rows = []
    for a, b in [P["main"], *P["secondary"]]:
        left, right = [record["policies"][p]["ids"][1] for p in (a, b)]
        row = dict(name=name, baseline=a, policy=b)
        intervals = []
        for rep, (g, ledger) in enumerate(zip(runs, costs, strict=True)):
            times = g["elapsed"]
            diff = paired(times[left], times[right], H["seed"]+i+rep*10000)
            intervals.append(diff)
            saving, lo, hi = diff
            extra = ledger[b]["setup_ns"]-ledger[a]["setup_ns"]
            full = ledger["all-policies"]["setup_ns"]-ledger[a]["setup_ns"]
            fields = dict(paired_ns=saving, lo_ns=lo, hi_ns=hi, fraction=saving/median(times[left]),
                          extra_ns=extra, R=break_even(extra, saving), R_lower=break_even(extra, lo),
                          full_extra_ns=full, full_R=break_even(full, saving),
                          fastest=median(times[right]) == min(map(median, times.values())))
            row.update({f"{k}_{rep}":v for k,v in fields.items()})
        row["result"] = verdict(left == right, intervals)
        rows.append(row)
    return rows



def summary(groups, costs, comparisons, subsets):
    result = dict(selection=SELECTED, comparisons={}, runs=[])
    for a in dict.fromkeys(r["baseline"] for r in comparisons):
        rows = [r for r in comparisons if r["baseline"] == a]
        result["comparisons"][a] = dict(Counter(r["result"] for r in rows))
    result["enumeration"] = dict(subsets=sum(r["subsets"] for r in subsets),
                                 equivalent=sum(r["equivalent"] for r in subsets),
                                 minimum=sum(r["J_is_minimum"] for r in subsets))
    raw = [r for r in comparisons if r["baseline"] == "seed"]
    for rep, run in enumerate(groups):
        samples = [r for g in run.values() for r in g["samples"]]
        layers = [r for g in run.values() for r in g["layers"]]
        info = dict(samples=len(samples), layers=len(layers),
                    max_abs=max(float(r["max_abs"]) for r in samples),
                    layer_error=max(float(r["max_abs"]) for r in layers),
                    free_peak=max(float(r["free_peak"]) for r in layers),
                    median_saving_ns=median(r[f"paired_ns_{rep}"] for r in raw),
                    median_fraction=median(r[f"fraction_{rep}"] for r in raw),
                    fastest=sum(r[f"fastest_{rep}"] for r in raw), medians_ns={})
        for policy in ("seed", "F", "J", "all-policies"):
            rows = [r for r in costs if r["repeat"] == rep and r["policy"] == policy]
            info["medians_ns"][policy] = {k:middle(rows, k) for k in rows[0]
                                          if k.endswith("_ns") and rows[0][k] != ""}
        result["runs"].append(info)
    return result


def report(first, second, out):
    decisions = frozen(first)
    if frozen(second) != decisions:
        raise ValueError("selection drift")
    for key in ("coverage.csv", "mutations.csv", "audit.json", "capture.json", "attempts.jsonl"):
        if file_id(first/key) != file_id(second/key):
            raise ValueError("audit drift: "+key)
    groups = [collect(folder, rep, decisions) for rep, folder in enumerate((first, second))]
    costs, comparisons, subsets = [], [], []
    for i, (name, record) in enumerate(decisions.items()):
        runs = [run[name] for run in groups]
        if runs[0]["inputs"] != runs[1]["inputs"]:
            raise ValueError("changed inputs across repeats")
        rows = [deployments(name, r, group, record) for r, group in enumerate(runs)]
        for ledger in rows:
            costs.extend(ledger.values())
        comparisons.extend(compare(name, i, record, runs, rows))
        subsets.append(deletion_oracle(name, record))
    totals = summary(groups, costs, comparisons, subsets)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [("costs", costs), ("paired", comparisons), ("deletions", subsets)]:
        output_csv(out/(name+".csv"), rows)
    save(out/"summary.json", totals)
    print(totals["comparisons"], totals["enumeration"])
    for run in totals["runs"]:
        print({k:v for k,v in run.items() if k != "medians_ns"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--first", type=Path, default=DATA/"first")
    ap.add_argument("--second", type=Path, default=DATA/"repeat")
    args = ap.parse_args()
    report(args.first, args.second, args.dest)
