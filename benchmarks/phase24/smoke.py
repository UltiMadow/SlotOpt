"""Client-side CKKS smoke test for accepted Phase 24 examples, without timing."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from .audit import write
from .cases import CONFIG, WEIGHTED, branch, consecutive, square, upstream


def experiments():
    for width in (64, 256):
        yield width, {"strict": consecutive(width), "compact": consecutive(width, compact=True)}
    yield 64, {mode: branch(mode) for mode in ("strict", "repair", "shared")}
    yield 64, {"matmul": upstream()[WEIGHTED]}
    yield 16, {"masked": square(True), "compact": square(False)}


def smoke():
    cfg = CONFIG["ckks"]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for group, (width, cases) in enumerate(experiments()):
        plans = {name: VerifiedPlan.from_case(case) for name, case in cases.items()}
        base = next(iter(plans.values()))
        if base.graph.width != width or any(plan.source_id != base.source_id for plan in plans.values()):
            raise AssertionError("source or width changed")
        client = Client(width, cfg["context_depth"])
        runners = {name: CheckedRunner(plan, client) for name, plan in plans.items()}
        for trial in range(cfg["rounds"]):
            x = rng.uniform(-cfg["bound"], cfg["bound"], base.shape)
            encrypted = client.encrypt(base.pack(x))
            expected = base.reference(x)
            for name, runner in runners.items():
                plan = plans[name]
                run = runner(encrypted)
                if run.ids != plan.ids or run.registers != plan.graph.outputs:
                    raise AssertionError("dispatch mismatch")
                error = check_final(client, run, expected, cfg["tolerance"])
                rows.append(dict(group=group, width=width, name=name, trial=trial,
                                 source=plan.source_id, target=plan.program_id, witness=plan.witness_id,
                                 steps=len(run.steps)-1, outputs=list(run.registers),
                                 levels=[run.steps[r].level for r in (0, *plan.ends)],
                                 max_abs_error=error))
    return dict(openfhe=version("openfhe"), settings=cfg, runs=rows,
                maximum=max(r["max_abs_error"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    data = smoke()
    write(args.report, data)
    print(len(data["runs"]), "checked executions, maximum public error", data["maximum"])
