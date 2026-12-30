"""Check the input and selected plans on one ciphertext per source and trial."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from benchmarks.phase24.audit import write
from benchmarks.phase24.cases import SUM64, SUM256
from slotopt.ckks import Client
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.reductions import search
from .cases import CONFIG, cases


def pairs():
    upstream, controls = cases()
    for name, case in [(k, upstream[k]) for k in (SUM64, SUM256)]+list(controls.items()):
        result = search(case, **CONFIG["limits"])
        seed = result.pools["S"][0].plan
        winner = result.winners["J"].plan
        if seed.source_id != winner.source_id or seed.graph.width != winner.graph.width:
            raise AssertionError("pair has inconsistent interfaces")
        yield name, seed, winner


def run():
    cfg = CONFIG["ckks"]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for name, seed, winner in pairs():
        client = Client(seed.graph.width, cfg["depth"])
        group = [("seed", seed), ("winner", winner)]
        runners = [CheckedRunner(plan, client) for _, plan in group]
        for trial in range(cfg["trials"]):
            x = rng.uniform(-cfg["bound"], cfg["bound"], seed.shape)
            encrypted, ref = client.encrypt(seed.pack(x)), seed.reference(x)
            for (key, plan), runner in zip(group, runners, strict=True):
                result = runner(encrypted)
                if result.ids != plan.ids or result.registers != plan.graph.outputs:
                    raise AssertionError("dispatch changed")
                err = check_final(client, result, ref, cfg["tolerance"])
                rows.append(dict(name=name, variant=key, trial=trial, source=plan.source_id,
                                 program=plan.program_id, witness=plan.witness_id,
                                 outputs=list(result.registers), steps=len(result.steps)-1,
                                 levels=[result.steps[r].level for r in (0, *plan.ends)],
                                 max_abs_error=err))
    return dict(openfhe=version("openfhe"), settings=cfg, runs=rows,
                maximum=max(r["max_abs_error"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    data = run()
    write(args.dest, data)
    print(len(data["runs"]), "checked executions, max public error", data["maximum"])
