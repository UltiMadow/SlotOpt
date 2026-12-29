"""Reproducible paired CKKS projection measurements. Run as a module."""

import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np

from slotopt.ckks import Client
from slotopt.compiler import Layout
from slotopt.schedule import Case, compile_case


PILOT = (Case(1, 8, False), Case(1, 8), Case(1, 13), Case(1, 16),
         Case(8, 8), Case(16, 4), Case(32, 2), Case(64, 1))


def metadata(client, seed, repeats):
    return dict(openfhe=version("openfhe"), numpy=np.__version__,
                python=platform.python_version(), system=platform.system(),
                machine=platform.machine(), ring_dimension=client.cc.GetRingDimension(),
                logical_slots=client.width, depth=client.depth, scale_mod_size=50,
                omp_threads=os.getenv("OMP_NUM_THREADS", "default"),
                blas_threads=os.getenv("OPENBLAS_NUM_THREADS", "default"),
                seed=seed, warmup=1, repeats=repeats, security="OpenFHE default",
                timing="online evaluation only, wall ms, randomized order per round",
                key_scope="union of the offsets in this run")


def variants(cases, compare_hoisting):
    """Preserve the original key format for non-paired studies."""
    if compare_hoisting:
        return [(case, hoist) for case in cases for hoist in (False, True)]
    return list(cases)


def measure(dest, cases, *, n=64, batch=1, slots=4096, depth=1, seed=7, repeats=10,
            compiler=compile_case, fixture=None, compare_hoisting=False, hoist_only=False,
            case_fields=None, projections=3):
    """Pair plans by workload, sharing a fresh encryption per distinct input layout."""
    if compare_hoisting and hoist_only:
        raise ValueError("choose one hoisting experiment")
    if (type(projections) is not int or projections < 1 or repeats < 1
            or not cases or len(set(cases)) != len(cases)):
        raise ValueError("expected positive projection count, positive repeats and distinct cases")
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    rng, order = np.random.default_rng(seed), random.Random(seed)
    if fixture is None:
        w = rng.uniform(-1, 1, (projections, n, n))
    else:
        w, features, provenance = fixture
        if w.shape != (projections, n, n) or features.shape != (n, batch):
            raise ValueError("incompatible weight or activation fixture")
    client = Client(slots, depth)
    plans, layouts, info = {}, {}, {}
    for case in cases:
        layout = Layout(n, batch, slots, case.r)
        graph = compiler(w, layout, case)
        plans[case] = client.prepare(graph)
        layouts[case] = Layout(n, batch, slots) if case.fixed else layout
        stats = graph.counts()
        info[case] = dict(n=n, batch=batch, slots=slots, depth=depth, seed=seed,
                          r=case.r, b=case.b, share=int(case.share), fixed=int(case.fixed),
                          rotations=stats.rotations, offsets=len(stats.offsets),
                          products=stats.products, masks=stats.masks, additions=stats.additions,
                          peak_live=stats.peak_live)
        if any(p.gather_width for p in cases):
            info[case]["gather_width"] = case.gather_width
        if any(p.shifted for p in cases):
            info[case]["shifted"] = int(case.shifted)
        if case_fields is not None:
            info[case].update(case_fields(case))
    details = metadata(client, seed, repeats)
    if compare_hoisting:
        details["hoisting"] = "paired, per-source precomputation inside online evaluation"
    if hoist_only:
        details["hoisting"] = "all schedules, per-source precomputation inside online evaluation"
    details["source"] = provenance if fixture is not None else "synthetic uniform [-1, 1]"
    details["offsets_union"] = sorted(client.offsets)
    dest.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    samples = {key: [] for key in variants(cases, compare_hoisting)}
    with dest.open("w", newline="") as stream:
        writer = None
        for iteration in range(-1, repeats):
            x = features if fixture is not None else rng.uniform(-1, 1, (n, batch))
            ref = Layout(n, batch, slots).expected(w @ x)
            encrypted = {l: client.encrypt(l.pack(x)) for l in dict.fromkeys(layouts.values())}
            queue = list(samples)
            order.shuffle(queue)
            for position, key in enumerate(queue):
                case, hoist = key if compare_hoisting else (key, hoist_only)
                run, ct = plans[case], encrypted[layouts[case]]
                start = time.perf_counter_ns()
                outputs = run(ct, hoist=hoist)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                actual = np.array([client.decode(y) for y in outputs])
                if actual.shape != ref.shape:
                    raise ValueError("invalid output shape")
                error = np.max(np.abs(actual - ref))
                if not error < 1e-6:
                    raise ArithmeticError(f"{case}, round {iteration}, max abs error {error}")
                row = dict(**info[case], iteration=iteration, position=position,
                           online_ms=elapsed, max_abs_error=float(error),
                           output_level=outputs[0].GetLevel())
                if any(y.GetLevel() != row["output_level"] for y in outputs):
                    raise ValueError("inconsistent projection levels")
                if compare_hoisting or hoist_only:
                    row.update(hoist=int(hoist),
                               precomputations=len(run.last_rotation) if hoist else 0,
                               fast_rotations=run.fast_rotations if hoist else 0)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if iteration >= 0:
                    samples[key].append(elapsed)
                del outputs
            stream.flush()
    for case, values in samples.items():
        print(case, "Q1 / median / Q3 (ms)", np.round(np.percentile(values, [25, 50, 75]), 3))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/pilot.csv")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    measure(args.output, PILOT, repeats=args.repeats)
