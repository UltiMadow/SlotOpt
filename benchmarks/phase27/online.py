"""Bound snapshot pairs, separate cold costs, randomized same-ciphertext runs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter_ns as clock

import numpy as np

from benchmarks.phase22.online import diagnose, logical
from benchmarks.phase26.study import output_csv
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.replay import load
from .audit import attempts
from .design import DATA, P, H, file_id, save, verify
from .planning import certificates, costs

# Recorded after pre-timing selection. Timing cannot change its winners.
SELECTED = "831a1b5785335c0cd37d5e24bce94da6e38b8e1b4d29fb2b135968ea1409340f"


def frozen(root):
    verify()
    if file_id(root/"selection.json") != SELECTED:
        raise ValueError("different frozen selection")
    decisions = load(root/"selection.json")
    if (decisions["lock"] != file_id(DATA/"lock.json") or decisions["unsafe"] or
            decisions["capture"] != file_id(root/"attempts.jsonl")):
        raise ValueError("safety gate blocked timing")
    return {n: v for n, v in decisions["selection"].items() if v["eligible"]}


def key_setup(name, plans):
    """All alternatives here need identical keys. Use a fresh context per graph."""
    import openfhe as fhe

    profiles = {(p.graph.width, p.graph.counts().offsets, bool(p.graph.counts().squares))
                for p in plans}
    if len(profiles) != 1:
        raise ValueError("incompatible key profiles")
    width, offsets, square = profiles.pop()
    records = []
    for k in range(P["key_repeats"]):
        start = clock()
        client = Client(width, H["depth"])
        middle = clock()
        client.ensure_keys(plans[0].graph)
        end = clock()
        tag = client.keys.publicKey.GetKeyTag()
        rot = len(fhe.SerializeEvalAutomorphismKeyString(fhe.BINARY, tag)) if offsets else 0
        mult = len(fhe.SerializeEvalMultKeyString(fhe.BINARY, tag)) if square else 0
        records.append(dict(name=name, trial=k, context_pair_ns=middle-start, eval_keys_ns=end-middle,
                            ring=client.cc.GetRingDimension(), rotation_bytes=rot, mult_bytes=mult,
                            distinct_offsets=len(offsets)))
    return client, records


def standalone_setup(plans, client, rng):
    """Time the checked preparation including constant encoding, after key setup."""
    seen, rows, runners = {}, [], {}
    for plan in plans:
        seen.setdefault(plan.program_id, plan)
    ids = list(seen)
    for trial in range(-1, P["validator_repeats"]):
        rng.shuffle(ids)
        for pid in ids:
            start = clock()
            runner = CheckedRunner(seen[pid], client)
            elapsed = clock()-start
            runners[pid] = runner
            if trial >= 0:
                rows.append(dict(program=pid, trial=trial, prepare_ns=elapsed))
    return rows, runners, seen


def measure(index, row, emitted, record, repeat, result):
    name = row["id"]
    rng = random.Random(H["seed"]+index+repeat*10000)
    inputs = np.random.default_rng(H["seed"]+index)
    artifacts = {tuple(e["ids"]):e["case"] for e in record["pool"]}
    picks = record["policies"]
    seed = tuple(artifacts[tuple(picks["seed"]["ids"])])
    result["certificates"] = certificates(name, record, rng)
    evidence_ns, trials = costs(name, record, row, emitted, seed, rng)
    result["evidence_ns"], result["planning"] = evidence_ns, trials
    plans = []
    selected = list(dict.fromkeys(tuple(v["ids"]) for v in picks.values()))
    for ids in selected:
        plan = VerifiedPlan.from_case(artifacts[ids], expected_source=picks["seed"]["ids"][0],
                                      budget=H["budget"])
        if plan.ids != ids:
            raise AssertionError("changed snapshot")
        plans.append(plan)
    base = plans[0]
    client, result["keys"] = key_setup(name, plans)
    result["prepare"], runners, bound = standalone_setup(plans, client, rng)
    result.update(samples=[], layers=[], warm=[])
    # Distinct witnesses of the same target require their own boundary checks.
    x = inputs.uniform(-P["bound"], P["bound"], base.shape)
    ct = client.encrypt(base.pack(x))
    for plan in plans:
        for layer in diagnose(client, ct, plan, artifacts[plan.ids][2], logical(seed[0], x)):
            result["layers"].append(dict(program=plan.program_id, witness=plan.witness_id, **layer))

    programs = list(runners)
    order_rng = random.Random(31*H["seed"]+index+repeat*10000)
    for pair in range(-P["warmups"], H["paired_rounds"]):
        x = inputs.uniform(-P["bound"], P["bound"], base.shape)
        expected = base.reference(x)
        input_id = sha256(x.tobytes()).hexdigest()
        ct = client.encrypt(base.pack(x))
        order_rng.shuffle(programs)
        for pos, pid in enumerate(programs):
            start = clock()
            run = runners[pid](ct, hoist=True)
            elapsed = clock()-start
            plan = bound[pid]
            if run.ids != plan.ids or run.registers != plan.graph.outputs:
                raise AssertionError("dispatch changed")
            error = check_final(client, run, expected, H["tolerance"])
            result["warm" if pair < 0 else "samples"].append(
                dict(program=pid, pair=pair, position=pos, input_id=input_id,
                     elapsed_ns=elapsed, max_abs=error))
            del run
    result["status"] = "OK"


def worker(root, index, repeat):
    decisions = frozen(root)
    row, runs = list(attempts(root))[index]
    emitted = next(a for a in runs if a.get("imported"))
    name = row["id"]
    result = dict(name=name, status="FAILED")
    try:
        measure(index, row, emitted, decisions[name], repeat, result)
    except Exception as exc:
        result["error"] = type(exc).__name__+": "+str(exc)[:500]
    print(json.dumps(result, allow_nan=False))


def collect(root, repeat):
    if repeat not in range(H["repeats"]):
        raise ValueError("repeat index outside protocol")
    records = frozen(root)
    dest = root/"online"
    dest.mkdir(exist_ok=False)
    groups = {k:[] for k in ("planning","certificates","keys","prepare","layers","samples","warm")}
    status = []
    for index, (row, _) in enumerate(attempts(root)):
        name = row["id"]
        if name not in records:
            status.append(dict(name=name, status="INELIGIBLE"))
            continue
        try:
            p = subprocess.run([sys.executable, "-m", "benchmarks.phase27.online", str(root),
                                "--repeat", str(repeat), "--worker", str(index)],
                               capture_output=True, text=True, timeout=P["worker_seconds"])
            if p.returncode:
                raise RuntimeError(p.stderr[-900:])
            data = json.loads(p.stdout)
            if data["name"] != name:
                raise ValueError("wrong worker result")
            for group in groups:
                groups[group].extend(dict(item, name=name) for item in data.pop(group, []))
        except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
            data = dict(name=name, status="FAILED", error=str(exc)[:900])
        print(index+1, name, data["status"], data.get("error",""), flush=True)
        status.append(data)
    save(dest/"run.json", dict(repeat=repeat, selected=SELECTED, python=platform.python_version(),
                               python_env=Path(sys.prefix).name, platform=platform.platform(),
                               threads=os.environ["OMP_NUM_THREADS"], status=status))
    for group, rows in groups.items():
        output_csv(dest/(group+".csv"), rows)
    if any(r["status"] == "FAILED" for r in status):
        raise SystemExit("one or more timed programs failed, see online/run.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--repeat", type=int, choices=(0,1), required=True)
    ap.add_argument("--worker", type=int)
    args = ap.parse_args()
    if args.worker is not None:
        worker(args.root, args.worker, args.repeat)
    else:
        collect(args.root, args.repeat)
