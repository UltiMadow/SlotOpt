"""One process per DAG. Charge individual key sets, then share ciphertexts within depth."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns as now

import numpy as np

from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from .calibrate import ROOT, SPEC, save
from .design import cases, checksum
from .freeze import bind, decide, selection


def identity(meta):
    return f'{meta["depth"]}-'+meta["ids"][1]


def compile_trials(src, profiles, record, rng):
    trials = []
    order = list(record["policies"])
    for i in range(-1, SPEC["compile_repeats"]):
        rng.shuffle(order)
        for k in order:
            start = now()
            case, d, _, _ = decide(src, k, profiles)
            cut = now()
            plan = bind(case, record["source"])
            end = now()
            meta = record["policies"][k]
            if list(plan.ids) != meta["ids"] or d != meta["depth"]:
                raise ValueError("different decision after freezing")
            if i >= 0:
                trials.append(dict(policy=k, trial=i, search_lower_ns=cut-start,
                                   verify_bind_ns=end-cut, total_ns=end-start))
    return trials


def prepare(client, plan):
    if client.cc.GetRingDimension() != 16384:
        raise ValueError("unexpected ring")
    return CheckedRunner(plan, client)


def trial(index, rep, *, diagnostics=True):
    profiles, records = selection()
    name, src = list(cases().items())[index]
    record = records[name]
    palette = {identity(m):m for m in record["policies"].values()}
    rng = random.Random(SPEC["seed"]+1000*rep+index)
    xgen = np.random.default_rng(SPEC["seed"]+index+10000)
    trials = compile_trials(src, profiles, record, rng) if diagnostics else []
    plans = {}
    for k, meta in palette.items():
        plan = bind(record["artifacts"][meta["ids"][1]], record["source"])
        if list(plan.ids) != meta["ids"]:
            raise ValueError("wrong binding")
        plans[k] = plan
    order = list(plans)
    setup = []
    if diagnostics:
        for i in range(SPEC["setup_repeats"]):
            rng.shuffle(order)
            for key in order:
                plan, depth = plans[key], palette[key]["depth"]
                start = now()
                c = Client(plan.graph.width, depth)
                t1 = now()
                c.ensure_keys(plan.graph)
                t2 = now()
                runner = prepare(c, plan)
                end = now()
                setup.append(dict(key=key, trial=i, context_ns=t1-start, keys_ns=t2-t1,
                                  prepare_ns=end-t2, total_ns=end-start))
                del c, runner
    base = next(iter(plans.values()))
    clients = {d:Client(base.graph.width,d) for d in sorted({v["depth"] for v in palette.values()})}
    runners = {k:prepare(clients[palette[k]["depth"]], v) for k,v in plans.items()}
    samples = []
    for pair in range(-1, SPEC["rounds"]):
        x = xgen.uniform(-SPEC["bound"], SPEC["bound"], base.shape)
        ref = base.reference(x)
        inputs = {d:c.encrypt(base.pack(x)) for d,c in clients.items()}
        fingerprint = sha256(x.tobytes()).hexdigest()
        rng.shuffle(order)
        for position, key in enumerate(order):
            d = palette[key]["depth"]
            runner, ct = runners[key], inputs[d]
            start = now()
            run = runner(ct)
            elapsed = now()-start
            if run.ids != plans[key].ids or run.registers != plans[key].graph.outputs:
                raise ValueError("misdirected execution")
            err = check_final(clients[d], run, ref, SPEC["tolerance"])
            samples.append(dict(key=key, pair=pair, position=position, input_id=fingerprint,
                                elapsed_ns=elapsed, max_abs=err))
            del run
    return dict(name=name, status="OK", planning=trials, setup=setup, samples=samples)


def collect(folder, rep):
    _, records = selection()
    folder.mkdir(parents=True, exist_ok=False)
    status = {}
    for index, name in enumerate(records):
        try:
            proc = subprocess.run([sys.executable, "-m", "benchmarks.phase28.online", str(folder),
                                   "--repeat", str(rep), "--worker", str(index)],
                                  capture_output=True, text=True, timeout=SPEC["timeout_s"])
            if proc.returncode:
                raise RuntimeError(proc.stderr[-1000:])
            data = json.loads(proc.stdout)
            if data["name"] != name:
                raise ValueError("case mismatch")
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            data = dict(name=name, status="FAILED", error=str(exc))
        save(folder/(name+".json"), data)
        status[name] = data["status"]
        print(name, status[name], data.get("error",""), flush=True)
    save(folder/"run.json", dict(repeat=rep, python_env=Path(sys.prefix).name,
                                selection=checksum(ROOT/"selection.json"), status=status))
    if "FAILED" in status.values():
        raise SystemExit("failed case retained, stop conclusions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--worker", type=int)
    args = ap.parse_args()
    if args.worker is not None:
        print(json.dumps(trial(args.worker, args.repeat), allow_nan=False))
    else:
        collect(args.folder, args.repeat)
