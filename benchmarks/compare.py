"""Audit two complete studies and compare outcomes without pooling their samples."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from benchmarks.audit import audit, check, records
from benchmarks.reproduce import require_studies


def trial_counts(root):
    timed = warmups = 0
    max_error = 0.0
    for phase in (2, 4, 5, 6, 7, 9, 10, 11, 13):
        for path in (root / f"phase{phase}").rglob("*.csv"):
            for row in records(path):
                if "online_ms" in row:
                    if int(row["iteration"]) < 0:
                        warmups += 1
                    else:
                        timed += 1
                    max_error = max(max_error, float(row["max_abs_error"]))
    return dict(timed=timed, warmups=warmups, max_abs_error=max_error)


def sizes(root):
    return {r["schedule"]: tuple(int(r[k]) for k in ("rotation_key_bytes", "input_bytes",
                                                      "output_bytes_total"))
            for i in (8, 9) for r in records(root / f"phase{i}/storage.csv")}


def phase13(table):
    experiments = {}
    for name in dict.fromkeys(r["workload"] for r in table):
        group = [r for r in table if r["workload"] == name]
        shifted, = [r for r in group if int(r["shifted"])]
        best = min((r for r in group if int(r["stacked"])), key=lambda r: float(r["median_ms"]))
        experiments[name] = dict(stacked_b=int(best["b"]), stacked_ms=float(best["median_ms"]),
                                 shifted_ms=float(shifted["median_ms"]),
                                 speed_ratio=float(best["median_over_shifted"]),
                                 shifted_wins=int(best["shifted_wins_vs_row"]),
                                 paired_rounds=int(best["repeats"]))
    return experiments


def summarize(root, report):
    policies = records(report / "policies.csv")
    joint = records(report / "joint.csv")
    choices = {r["workload"]: {k: int(r[k]) for k in ("r", "b", "shifted", "gather_width")}
               for r in policies if r["policy"] == "joint"}
    gaps = {r["workload"]: float(r["gap_pct"]) for r in policies if r["policy"] == "joint"}
    errors = [float(r["prediction_error_pct"]) for r in joint]
    tuned = {f"{r['n']}-b{r['batch']}-{r['boundary']}": [int(r["r"]), int(r["b"])]
             for path in sorted((root / "phase4").glob("*/selection.csv"))
             for r in records(path) if r["model"] == "full"}
    return dict(**trial_counts(root), phase4_selections=tuned, joint_selections=choices,
                joint_gaps_pct=gaps, joint_measured=len(joint),
                median_absolute_prediction_error_pct=median(abs(v) for v in errors),
                underpredictions=sum(v < 0 for v in errors),
                route_checks=len(records(root / "phase12/routes.csv")),
                matched_depth=phase13(records(report / "stacked.csv")))


def contract(root, report):
    fields = ("workload", "n", "batch", "stacked", "shifted", "gather_width", "r", "b",
              "rotations", "offsets", "products", "masks", "additions", "output_level",
              "depth", "hoist", "precomputations", "fast_rotations", "repeats")
    configurations = {p.name: json.loads(p.read_text()) for p in (root / "phase13").glob("*.json")}
    return configurations, sorted(tuple(r[k] for k in fields) for r in records(report / "stacked.csv"))


def compare(original, replay):
    with TemporaryDirectory() as tmp:
        reports = [Path(tmp) / name for name in ("original", "replay")]
        for source, dest in zip((original, replay), reports, strict=True):
            require_studies(source)
            audit(source, dest)
        check(contract(original, reports[0]) == contract(replay, reports[1]),
              "phase 13 settings or plans differ")
        a, b = summarize(original, reports[0]), summarize(replay, reports[1])
    changes = {}
    for policy in ("phase4_selections", "joint_selections"):
        changes[policy] = sorted(k for k in a[policy] if a[policy][k] != b[policy][k])
    return dict(original=a, replay=b, changed_picks=changes, phase13_contract_match=True,
                same_serialized_sizes=sizes(original) == sizes(replay))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--replay", type=Path, default=Path("replications/phase14"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/comparison.json"))
    args = parser.parse_args()
    if args.original.resolve() == args.replay.resolve():
        parser.error("choose two different study directories")
    summary = compare(args.original, args.replay)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print("Compared independent studies:", args.output)
