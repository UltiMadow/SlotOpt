"""Prespecified workloads and deterministic selection. No timing feedback."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from slotopt.copies import export_copies
from slotopt.dag import DAG, calibration, source_for
from slotopt.replay import load

PROTOCOL = Path(__file__).with_name("protocol.json")
CONFIG = load(PROTOCOL)
BASE, MIXED = CONFIG["profiles"]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check_inputs():
    for f, expected in CONFIG["profiles"].items():
        if digest(f) != expected:
            raise ValueError(f"calibration digest mismatch for {f}")


def copies(n, branches):
    rng = np.random.default_rng(CONFIG["weights"]+n)
    w, u, v = rng.uniform(-0.1, 0.1, (3, n, n))
    k = (np.arange(n)[None, :]-np.arange(n)[:, None]) % n
    even = (k//(n//4)) % 2 == 0
    return w*(k < max(1, n//32)), [u*even, v*~even][:branches]


def source(name, model=None):
    if name == "bert4":
        from examples.ffn_layout_probe import load_ffn
        if not model or digest(model) != CONFIG["model"]:
            raise ValueError("pinned checkpoint required")
        w, u = load_ffn(model)
        return source_for(128, 8, [(w, 0), ("square", 1), (u, 2), ("add", 0, 3)], [4])
    n = 128 if name == "fork128" else 8
    rng = np.random.default_rng(CONFIG["weights"]+CONFIG["cases"].index(name))
    w, u, v = rng.uniform(-0.1, 0.1, (3, n, n))
    w *= (np.arange(n)[None, :]-np.arange(n)[:, None]) % n < 3*n//4
    if name == "skip8":
        return source_for(n, 2, [(w, 0), ("square", 1), (u, 2), ("add", 1, 3)], [4])
    return source_for(n, 2 if n == 8 else 8,
                      [("square" if n == 128 else w, 0), (u, 1), (v, 1)], [2, 3])


def candidates(name, model=None):
    """Each timing starts from the same in-memory weights or decoded source."""
    if name.startswith(("copies", "union")):
        n = 128 if name == "copies128" else 8
        batch = b = 2 if n == 8 else 8
        w, consumers = copies(n, 2 if name == "union8" else 1)
        for policy, layout in (("strict", "shift4"), ("demand", "shift4"),
                               ("periodic", "periodic"), ("shift2", "shift2")):
            t = perf_counter_ns()
            case = export_copies(w, consumers, batch, b, layout, relax=policy == "demand")
            yield policy, case, perf_counter_ns()-t, dict(layout=layout, baby=b)
        return
    src = source(name, model)
    p = calibration(BASE, MIXED, len(src["input"]))
    widths = CONFIG["widths"][str(src["features"])]
    options = dict(widths=widths, reserve=int(name == "skip8"), limit=CONFIG["transitions"])
    for policy in ("canonical", "greedy", "dp", "private", "unshared"):
        t = perf_counter_ns()
        dag = DAG(src, p, share=policy not in ("private", "unshared"), **options)
        if policy == "unshared":
            path = dag.initial
            for choice in best.choices:
                path = dag.extend(path, choice)
        else:
            path = dag.solve("dp" if policy == "private" else policy)
        case = dag.export(path)
        elapsed = perf_counter_ns()-t
        info = dict(path=path.label(), levels=path.levels, predicted_ns=path.score,
                    offsets=sorted(path.offsets), share=dag.share)
        if policy in ("dp", "private"):
            if policy == "dp":
                best = path
            scores = [p.score for p in dag.enumerate_paths()]
            if path.score != min(scores):
                raise AssertionError("search disagrees with exhaustive minimum")
            info.update(feasible=len(scores), oracle_ns=min(scores))
        yield policy, case, elapsed, info


def record(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
