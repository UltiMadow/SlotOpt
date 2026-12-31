"""Replay the two-cut example and reject a wrong rotation before dispatch."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.shared_dag import export, verify_export
from slotopt.ckks import Client
from slotopt.contextual import digest
from slotopt.execute import check_final
from slotopt.execution import CheckedRunner
from slotopt.replay import load
from slotopt.shared import recover, NoWitness
from benchmarks.polynomials import difference


def example():
    case = load(Path("results/phase33/held/flat.json"))["join-16-2/interleaved"]
    src,t = case["src"],case["target"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/"demo"
        first = export(src,t,root)
        plan = verify_export(src,t,root)
        if first.ids!=plan.ids:
            raise ValueError("replay mismatch")
    bad = deepcopy(t)
    bad["ops"][20][2] += 1
    delta = difference(src,bad)
    if not delta:
        raise ValueError("rotation change is equivalent")
    try:
        recover(src,bad,expected_source=digest(src))
    except NoWitness:
        return plan,delta
    raise ValueError("accepted changed output")


if __name__=="__main__":
    plan,delta = example()
    client = Client(plan.graph.width,plan.graph.counts().depth)
    x = np.random.default_rng(34).uniform(-.1,.1,plan.shape)
    out = CheckedRunner(plan,client)(client.encrypt(plan.pack(x)))
    error = check_final(client,out,plan.reference(x),1e-6)
    print(json.dumps(dict(verified=plan.ids,outputs=out.registers,
                          rejected_rotation=21,coefficient_change=delta,max_abs=error)))
