"""Select and validate all programs before any online timing."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import os
from pathlib import Path
import platform
from time import perf_counter_ns

from slotopt.bridge import VerifiedPlan
from slotopt.dag import calibration
from slotopt.dag_lowering import recount
from slotopt.lowering import write_case

from .design import BASE, MIXED, CONFIG, PROTOCOL, candidates, check_inputs, digest, record


def files(path):
    return tuple(path / (k+".json") for k in ("source", "program", "witness"))


def controls():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(key) != str(CONFIG["threads"]):
            raise ValueError(f"set {key} to {CONFIG['threads']}")


def selection(root, name, model=None):
    records = {}
    checked = {}
    trusted = None
    for policy, case, elapsed, details in candidates(name, model):
        dest = root / name / policy
        paths = write_case(dest, case)
        ids = tuple(map(digest, paths))
        if trusted and ids[0] != trusted:
            raise ValueError("source changed within comparison")
        trusted = ids[0]
        if ids not in checked:
            t = perf_counter_ns()
            plan = VerifiedPlan.from_files(*paths, budget=CONFIG["budget"], expected_source=trusted)
            check_ns = perf_counter_ns()-t
            if plan.ids != ids:
                raise ValueError("digest changed during validation")
            stats = asdict(plan.graph.counts())
            if stats["depth"] > CONFIG["depth"]:
                raise ValueError("frozen plan exceeds the context depth")
            profile = calibration(BASE, MIXED, plan.graph.width)
            total = recount(plan.graph, profile["prices"], profile["mixed"])
            checked[ids] = dict(checked_as=policy, check_bind_ns=check_ns, work=plan.work,
                                counts=stats, cost_ns=total, instructions=len(plan.graph.ops),
                                slots=plan.graph.width, cuts=list(plan.ends),
                                free=[b["slots"].count("any") for b in case[2]["blocks"]])
        evidence = checked[ids]
        if "predicted_ns" in details and (details["predicted_ns"] != evidence["cost_ns"]
                or list(evidence["counts"]["offsets"]) != details["offsets"]):
            raise ValueError("model disagrees with actual IR")
        records[policy] = dict(source=ids[0], program=ids[1], witness=ids[2],
                               compile_ns=elapsed, decision=details, **evidence)
        print(name, policy, ids[1][:9], evidence["counts"]["products"],
              evidence["free"], flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    controls()
    check_inputs()
    if digest(args.model) != CONFIG["model"]:
        raise ValueError("checkpoint digest mismatch")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    manifest = dict(protocol=digest(PROTOCOL), cpu=cpu, python=platform.python_version(),
                    kernel=platform.release(), packages={k: version(k) for k in
                    ("numpy", "openfhe", "safetensors")}, cases={})
    for name in CONFIG["cases"]:
        manifest["cases"][name] = selection(root, name, args.model)
    record(root / "selection.json", manifest)
    print("selection", digest(root / "selection.json"))


if __name__ == "__main__":
    main()
