"""Checked paired measurement of a previously frozen program pool."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from benchmarks.chain import write_csv
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.replay import load

from .design import CONFIG, PROTOCOL, check_inputs, digest, record
from .freeze import controls, files


def logical(src, x):
    values = [x]
    for node in src["nodes"]:
        a = values[node["args"][0]]
        if node["op"] == "linear":
            y = np.asarray(node["weights"]) @ a
        elif node["op"] == "square":
            y = a*a
        else:
            y = a+values[node["args"][1]]
        values.append(y)
    return values


def diagnose(client, ct, plan, proof, reference):
    """Local-only separate run. Never expose private cuts in a timed program."""
    observed = replace(plan.graph, outputs=plan.ends)
    out = client.prepare(observed)(ct, hoist=True)
    for index, (cut, block, expected) in enumerate(zip(out, proof["blocks"], reference[1:],
                                                       strict=True), 1):
        actual = client.decode(cut)
        if not np.isfinite(actual).all():
            raise ValueError("non-finite layer")
        slots = block["slots"]
        want = np.array([expected.ravel()[s] if isinstance(s, int) else 0 for s in slots])
        fixed = np.array([s != "any" for s in slots])
        errors = np.abs(actual[fixed]-want[fixed])
        if not len(errors) or errors.max() > CONFIG["tolerance"]:
            raise ValueError(f"wrong boundary {index}")
        yield dict(node=index, level=cut.GetLevel(), promised=int(fixed.sum()),
                   free=len(slots)-int(fixed.sum()), max_abs=float(errors.max()),
                   p95_abs=float(np.quantile(errors, .95)),
                   free_peak=float(np.max(np.abs(actual[~fixed]), initial=0)))


def key_bytes(width, offsets):
    if not offsets:
        return 0
    return int(subprocess.check_output([sys.executable, "-m", "benchmarks.dag", "--keys",
                *map(str, (width, CONFIG["depth"], *offsets))], text=True))


def measure(root, dest, name, case):
    first = next(iter(case))
    src = load(root / name / first / "source.json")
    slots = len(src["input"])
    client = Client(slots, CONFIG["depth"])
    trial = CONFIG["cases"].index(name)
    rng = np.random.default_rng(CONFIG["input"]+trial)
    order_rng = random.Random(CONFIG["order"]+trial)
    def incoming():
        x = rng.uniform(-CONFIG["bound"], CONFIG["bound"], (src["features"], src["batch"]))
        ref = logical(src, x)
        expected = tuple(np.tile(ref[o["node"]].ravel(), 4) for o in src["outputs"])
        return x, ref, expected, client.encrypt(np.tile(x.ravel(), 4))

    x, values, expected, ct = incoming()
    runners, sizes = {}, {}
    setup, layers, rows = [], [], []
    for policy, row in case.items():
        paths = files(root / name / policy)
        ids = row["source"], row["program"], row["witness"]
        if ids[0] != case[first]["source"] or tuple(map(digest, paths)) != ids:
            raise ValueError("artifact changed after freeze")
        pid = row["program"]
        if pid in runners:
            continue
        plan = VerifiedPlan.from_files(*paths, expected_source=ids[0], budget=CONFIG["budget"])
        if plan.ids != ids:
            raise ValueError("loaded different files")
        np.testing.assert_array_equal(plan.pack(x), np.tile(x.ravel(), 4))
        np.testing.assert_allclose(plan.reference(x), expected, atol=1e-12, rtol=0)
        offsets = plan.graph.counts().offsets
        if offsets not in sizes:
            sizes[offsets] = key_bytes(slots, offsets)
        run = CheckedRunner(plan, client)
        runners[pid] = run
        warm = run(ct)
        err = check_final(client, warm, expected, CONFIG["tolerance"])
        setup.append(dict(name=name, program=pid, key_bytes=sizes[offsets], error=err,
                          fast=sum(s.fast for s in warm.steps), ring=client.cc.GetRingDimension()))
        for cut in diagnose(client, ct, plan, load(paths[2]), values):
            layers.append(dict(name=name, program=pid, **cut))
        del warm, plan
    print(name, "timing", len(runners), "programs", flush=True)
    for pair in range(CONFIG["rounds"]):
        x, _, expected, ct = incoming()
        input_id = sha256(x.tobytes()).hexdigest()
        order = list(runners)
        order_rng.shuffle(order)
        for position, pid in enumerate(order):
            t = perf_counter_ns()
            result = runners[pid](ct, hoist=True)
            ns = perf_counter_ns()-t
            err = check_final(client, result, expected, CONFIG["tolerance"])
            rows.append(dict(name=name, pair=pair, position=position, program=pid,
                             input_id=input_id, elapsed_ns=ns, max_abs=err))
            del result
    for filename, entries in (("warmup", setup), ("layers", layers), ("samples", rows)):
        write_csv(dest / f"{name}-{filename}.csv", entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", choices=CONFIG["cases"])
    parser.add_argument("--selection")
    args = parser.parse_args()
    controls()
    check_inputs()
    frozen = args.root / "selection.json"
    selection_id = digest(frozen)
    selected = load(frozen)
    if selected["protocol"] != digest(PROTOCOL) or list(selected["cases"]) != CONFIG["cases"]:
        raise ValueError("different protocol")
    if args.worker:
        if args.selection != selection_id:
            raise ValueError("selection has changed")
        measure(args.root, args.output, args.worker, selected["cases"][args.worker])
        return
    args.output.mkdir(parents=True, exist_ok=False)
    status = {}
    for name in CONFIG["cases"]:
        try:
            subprocess.run([sys.executable, "-m", "benchmarks.phase22.online", str(args.root),
                            str(args.output), "--worker", name, "--selection", selection_id],
                           timeout=CONFIG["timing_limit_s"], check=True)
            status[name] = "OK"
        except subprocess.TimeoutExpired:
            status[name] = "TIMEOUT"
        except subprocess.CalledProcessError as error:
            status[name] = f"FAILED {error.returncode}"
    record(args.output / "status.json", dict(selection=selection_id, status=status))
    if set(status.values()) != {"OK"}:
        raise SystemExit("incomplete measured pool")


if __name__ == "__main__":
    main()
