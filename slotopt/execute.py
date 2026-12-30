"""Local client demo. Execute only a newly accepted three-file snapshot."""

import argparse
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .bridge import VerifiedPlan
from .ckks import Client
from .execution import CheckedRunner
from .validation import DEFAULT_BUDGET


def check_final(client, run, expected, tolerance=1e-6):
    """Only the client decrypts, and only ordered public results are supplied."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tolerance")
    worst = 0.0
    for index, (ct, ref) in enumerate(zip(run.outputs, expected, strict=True)):
        decoded = client.decode(ct)
        if decoded.shape != ref.shape or not np.isfinite(decoded).all() or not np.isfinite(ref).all():
            raise ValueError(f"output {index}: invalid shape or non-finite value")
        errors = np.abs(decoded - ref)
        slot = int(np.argmax(errors))
        if errors[slot] > tolerance:
            raise ValueError(f"output {index}, slot {slot}: absolute error "
                             f"{errors[slot]:.6g} exceeds {tolerance}")
        worst = max(worst, float(errors[slot]))
    return worst


def trace_record(plan, run):
    if run.ids != plan.ids or run.registers != plan.graph.outputs:
        raise ValueError("run belongs to a different snapshot")
    return dict(source_sha256=run.ids[0], program_sha256=run.ids[1], witness_sha256=run.ids[2],
                width=plan.graph.width, work=plan.work, boundaries=(0, *plan.ends),
                outputs=run.registers, steps=[asdict(step) for step in run.steps])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "program", "witness"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--strategy", choices=("paths", "memo"), default="paths")
    parser.add_argument("--expected-source", help="pinned SHA-256 of the trusted source bytes")
    parser.add_argument("--input", help="logical feature-by-token JSON matrix, otherwise seeded")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--ordinary", action="store_true", help="disable fast rotations")
    parser.add_argument("--trace", type=Path, help="new file for the complete instruction trace")
    args = parser.parse_args()
    try:
        plan = VerifiedPlan.from_files(args.source, args.program, args.witness,
                                       budget=args.budget, expected_source=args.expected_source,
                                       strategy=args.strategy)
        x = (np.random.default_rng(741).uniform(-0.1, 0.1, plan.shape) if args.input is None
             else json.loads(args.input))
        expected, packed = plan.reference(x), plan.pack(x)
        required = max(1, plan.graph.counts().depth)
        depth = required if args.depth is None else args.depth
        if depth < required:
            raise ValueError("insufficient multiplicative depth")
        client = Client(plan.graph.width, depth)
        runner = CheckedRunner(plan, client)
        run = runner(client.encrypt(packed), hoist=not args.ordinary)
        record = trace_record(plan, run)
        record["context_depth"] = depth
        if args.trace:
            with args.trace.open("x", encoding="utf-8") as f:
                json.dump(record, f, allow_nan=False, separators=(",", ":"))
                f.write("\n")
        error = check_final(client, run, expected)
        print(json.dumps(dict(status="CHECKED", program_sha256=plan.program_id,
                              instructions=len(run.steps)-1, output_registers=run.registers,
                              levels=[run.steps[i].level for i in record["boundaries"]],
                              max_abs_error=error)))
        return 0
    except (ValueError, RuntimeError, OSError, TypeError, OverflowError) as error:
        print(json.dumps(dict(status="STOPPED", detail=str(error))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
