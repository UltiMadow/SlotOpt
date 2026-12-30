"""One local OpenFHE check of each executable snapshot after strategy agreement."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from benchmarks.phase24.audit import write
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.replay import load
from .cases import DATA, inventory
from .study import controls


def snapshots(capture):
    for group, name, case, _ in inventory(capture):
        if case is not None and len(case) == 3:
            yield group, name, case
    for group, name, case in controls():
        if group == "fork":
            yield group, name, case


def smoke(capture):
    config = dict(seed=2601, depth=3, tolerance=1e-6, bound=0.1, strategy="memo")
    rng = np.random.default_rng(config["seed"])
    clients, rows = {}, []
    for group, name, case in snapshots(capture):
        seed = VerifiedPlan.from_case(case)
        plan = VerifiedPlan.from_case(case, strategy=config["strategy"])
        if plan.ids != seed.ids or plan.graph != seed.graph:
            raise AssertionError("different snapshots: "+name)
        width = plan.graph.width
        if width not in clients:
            clients[width] = Client(width, config["depth"])
        client = clients[width]
        x = rng.uniform(-config["bound"], config["bound"], plan.shape)
        run = CheckedRunner(plan, client)(client.encrypt(plan.pack(x)))
        if run.ids != plan.ids or run.registers != plan.graph.outputs:
            raise AssertionError("dispatch changed: "+name)
        error = check_final(client, run, plan.reference(x), config["tolerance"])
        rows.append(dict(group=group, name=name, width=width, ids=plan.ids,
                         outputs=run.registers, steps=len(run.steps)-1, max_abs_error=error))
    return dict(openfhe=version("openfhe"), settings=config, runs=rows,
                maximum=max(r["max_abs_error"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--capture", type=Path, default=DATA/"rotom.json")
    args = parser.parse_args()
    data = smoke(load(args.capture))
    write(args.dest, data)
    print(len(data["runs"]), "checked executions, maximum public error", data["maximum"])
