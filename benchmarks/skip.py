"""Diagnostic ablation of the last-output-only merge on the fixed skip graph."""

import argparse
import json
from pathlib import Path

from benchmarks.dag import measure, workloads, write_csv
from slotopt.dag import DAG, calibration


def prefix_choices(dag):
    """Keep one cheapest prefix per live skip layout before the final add."""
    winners = {}
    for plan in dag.enumerate_paths():
        prefix = dag.initial
        for choice in plan.choices[:-1]:
            prefix = dag.extend(prefix, choice)
        state = dict(prefix.live)
        if set(state) != {1, 3} or state[3].layout != "periodic" or state[3].level != 3:
            raise ValueError("expected skip and main outputs with one last-output state")
        skip = state[1].layout
        if skip not in winners or winners[skip][0] > prefix.score:
            winners[skip] = prefix.score, plan
    return winners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, src, reserve = next(w for w in workloads() if w[0] == "skip")
    profile = calibration("results/phase20/calibration.json", "results/phase21/additions.json", 64)
    dag = DAG(src, profile, widths=(2, 3, 4), reserve=reserve)
    winners = prefix_choices(dag)
    picks = {k: (dag, p) for k, (_, p) in winners.items()}
    picks["dp"] = dag, dag.solve()
    experiment = dict(input_seed=741, order_seed=21001, rounds=15,
                      last_only=min(winners, key=lambda k: winners[k][0]),
                      prefix_ns={k: cost for k, (cost, _) in winners.items()},
                      choices={k: dict(path=p.label(), score_ns=p.score) for k, (_, p) in picks.items()})
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump(experiment, stream, indent=2)
        stream.write("\n")
    rows, times = measure("skip", picks, experiment)
    write_csv(args.output / "strategies.csv", rows)
    write_csv(args.output / "samples.csv", times)


if __name__ == "__main__":
    main()
