"""Plan a DAG from a trusted JSON source, export a checked snapshot and optionally run it."""
import argparse
from dataclasses import asdict
import json
from math import isclose
from pathlib import Path

import numpy as np

from slotopt.bridge import VerifiedPlan
from slotopt.contextual import digest, optimize
from slotopt.lowering import write_case
from slotopt.replay import load


def deploy(source, profiles, output, *, calls=100, widths=(2,4), fixed=None,
           online_only=False, key_cap=None, reserve=0, execute=False):
    if fixed is not None:
        profiles = [p for p in profiles if p["depth"] == fixed]
    sid = digest(source)
    choice = optimize(source, profiles, calls=calls, widths=widths, cold=not online_only,
                      key_cap=key_cap, reserve=reserve)
    selected, triple = choice.materialize(expected_source=sid)
    files = write_case(output, triple)
    plan = VerifiedPlan.from_files(*files, expected_source=sid, budget=60_000_000)
    if plan.ids != selected.plan.ids:
        raise ValueError("deployment snapshot changed")
    record = dict(source=sid, program=plan.program_id, witness=plan.witness_id,
                  profile=selected.profile_id, layout=selected.path, online_only=online_only,
                  required_depth=plan.graph.counts().depth, offsets=plan.graph.counts().offsets,
                  predicted_total_ns=selected.cost.total_ns, **asdict(selected.cost))
    if execute:
        from importlib.metadata import version
        from slotopt.ckks import Client
        from slotopt.execute import check_final
        from slotopt.execution import CheckedRunner

        p = choice.profile
        client = Client(plan.graph.width, selected.cost.depth)
        if (p["openfhe"] != version("openfhe") or client.cc.GetRingDimension() != p["ring"]
                or client.cc.GetScalingTechnique().name != p["mode"]):
            raise ValueError("runtime does not match calibration")
        values = np.random.default_rng(28).uniform(-0.1,0.1,plan.shape)
        runner = CheckedRunner(plan, client)
        result = runner(client.encrypt(plan.pack(values)))
        if (result.ids != plan.ids or result.registers != plan.graph.outputs
                or any(not isclose(s.scale,p["scales"][s.level],rel_tol=1e-12)
                       for s in result.steps)):
            raise ValueError("execution does not match deployment")
        record.update(max_abs=check_final(client,result,plan.reference(values)), checked=True)
    with (output/"deployment.json").open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write("\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--source", type=Path)
    arg.add_argument("--demo", help="a Phase 28 case, e.g. fork-b1")
    parser.add_argument("--calibration", type=Path, default=Path("results/phase28/calibration.json"))
    parser.add_argument("--fixed", type=int)
    parser.add_argument("--online-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--reserve", type=int, default=0)
    parser.add_argument("--key-cap", type=int)
    parser.add_argument("--widths", type=int, nargs="+", default=[2,4])
    args = parser.parse_args()
    if args.demo:
        from benchmarks.phase28.design import cases
        src = cases()[args.demo]
    else:
        src = load(args.source)
    data = deploy(src, load(args.calibration)["profiles"], args.output,
                  calls=args.calls, widths=args.widths, fixed=args.fixed, key_cap=args.key_cap,
                  reserve=args.reserve, execute=args.execute, online_only=args.online_only)
    print(json.dumps(data,indent=2,allow_nan=False))
