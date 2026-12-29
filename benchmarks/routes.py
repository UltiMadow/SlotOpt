"""Recompile the phase 10 and 11 plans with symbolic labels and original weights."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from benchmarks import capacity, joint
from benchmarks.bert import DIGEST, load_fixture
from slotopt.compiler import Layout
from slotopt.routing import verify_routes, weight_labels
from slotopt.schedule import compile_case, estimate


def runs(root):
    cap = json.loads((root / "phase10/design.json").read_text())
    if cap != capacity.manifest():
        raise ValueError("unexpected capacity study")
    for (n, batch), cases in capacity.workloads(cap).items():
        if cases:
            yield 10, f"n{n}-b{batch}", n, batch, cap["slots"], cap["seed"], cases
    study = json.loads((root / "phase11/design.json").read_text())
    if study != joint.design(study["costs"]):
        raise ValueError("unexpected policy study")
    for name, spec in study["workloads"].items():
        yield 11, name, spec["n"], spec["batch"], study["slots"], study["seed"], joint.measured(spec)


def describe(phase, name, index, n, batch, seed, case):
    source = DIGEST if name == "bert" else f"uniform-seed-{seed}"
    return dict(phase=phase, workload=name, plan_id=index, n=n, batch=batch, source=source,
                **asdict(case))


def validate(root, model, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", newline="") as stream:
        writer = None
        for phase, name, n, batch, slots, seed, cases in runs(root):
            print(f"Phase {phase} {name}: checking {len(cases)} schedules", flush=True)
            if name == "bert":
                w, _, _ = load_fixture(model)
            else:
                w = np.random.default_rng(seed).uniform(-1, 1, (3, n, n))
            boundary = Layout(n, batch, slots)
            for i, case in enumerate(cases):
                internal = Layout(n, batch, slots, case.r)
                tagged = compile_case(weight_labels(n), internal, case)
                actual = compile_case(w, internal, case)
                coverage = verify_routes(tagged, boundary, concrete=actual, weights=w)
                row = describe(phase, name, i, n, batch, seed, case)
                row.update(asdict(coverage))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                del tagged, actual
            stream.flush()


def audit_routes(root):
    """Check recorded coverage against the schedule manifests and analytic counts."""
    with (root / "phase12/routes.csv").open(newline="") as stream:
        observed = list(csv.DictReader(stream))
    expected = []
    for phase, name, n, batch, slots, seed, cases in runs(root):
        for i, case in enumerate(cases):
            row = describe(phase, name, i, n, batch, seed, case)
            row.update(slots=slots, projections=3, terms=3*n*slots,
                       weight_entries=estimate(n, batch, slots, case).products*slots,
                       substitutions_checked=True)
            expected.append({k: str(v) for k, v in row.items()})
    if observed != expected:
        raise ValueError("route coverage differs from schedule manifests")
    print(f"Routing records: {len(observed)} schedules, "
          f"{sum(int(r['terms']) for r in observed)} output terms, "
          f"{sum(int(r['weight_entries']) for r in observed)} weight entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/routes.csv"))
    args = parser.parse_args()
    validate(args.root, args.model, args.output)
