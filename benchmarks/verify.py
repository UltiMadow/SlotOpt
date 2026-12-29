"""Deterministic verification controls and one encrypted counterexample replay."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from slotopt.ckks import Client
from slotopt.compiler import Layout, compile_projections
from slotopt.ir import Builder
from slotopt.runtime import Plain, Prepared
from slotopt.verify import verify


def blocked_diagonal(w, layout, *, masked):
    """Contiguous tokens. Omitting the wrap mask is a deliberate negative control."""
    n = layout.n
    b = Builder(layout.slots)
    i = np.arange(layout.slots) % n
    shifts = [b.x]
    for k in range(1, n):
        shifted = b.rotate(b.x, k)
        if masked:
            a = b.mul(shifted, (i + k < n).astype(int), mask=True)
            z = b.mul(b.rotate(b.x, k - n), (i + k >= n).astype(int), mask=True)
            shifted = b.add(a, z)
        shifts.append(shifted)
    outputs = []
    for matrix in w:
        y = None
        for k, source in enumerate(shifts):
            p = b.mul(source, matrix[i, (i+k) % n])
            y = p if y is None else b.add(y, p)
        outputs.append(y)
    return b.finish(*outputs)


def controls(w, layout):
    standard = compile_projections(w, layout, 3)
    repaired = blocked_diagonal(w, layout, masked=True)
    yield "interleaved", standard, False
    yield "blocked_masked", repaired, True
    yield "blocked_unmasked", blocked_diagonal(w, layout, masked=False), True
    for name, kind in [("rotation_direction", "rotate"), ("mask_boundary", "mask"),
                       ("pre_rotation", "mul"), ("tail", "mul")]:
        graph = repaired if kind == "mask" else standard
        ops = list(graph.ops)
        positions = [j for j, o in enumerate(ops) if o.kind == kind]
        index = positions[-1] if kind == "mul" else positions[0]
        op = ops[index]
        if kind == "rotate":
            ops[index] = replace(op, shift=layout.slots-op.shift)
        else:
            values = list(op.weights)
            if name == "tail":
                values = [0]*layout.slots
            elif name == "pre_rotation":
                values = np.roll(values, -3*layout.batch).tolist()
            else:
                values[-1] = 1 - values[-1]
            ops[index] = replace(op, weights=tuple(values))
        yield name, replace(graph, ops=tuple(ops)), kind == "mask"


def probes(*, encrypted=True):
    layout = Layout(4, 2, 8)
    w = np.arange(1, 49).reshape(3, 4, 4)
    rng = np.random.default_rng(7)
    examples = [np.ones((4, 2), dtype=int), rng.integers(-8, 9, (4, 2))]
    data = {}
    for name, graph, blocked in controls(w, layout):
        run = Prepared(graph, Plain())
        witness = verify(graph, w, layout, blocked=blocked)
        def pack(x):
            return x.T.ravel() if blocked else x.ravel()
        def reference(x):
            return np.stack([pack(matrix @ x) for matrix in w])
        def matches(x):
            return np.array_equal(run(pack(x)), reference(x))
        if witness is not None and matches(witness.input(layout)):
            raise AssertionError("counterexample did not replay")
        data[name] = dict(ones_match=matches(examples[0]), random_match=matches(examples[1]),
                          witness=asdict(witness) if witness else None)
        if name == "blocked_unmasked" and encrypted:
            client = Client(8)
            run_ckks = client.prepare(graph)
            x = witness.input(layout)
            values = run_ckks(client.encrypt(pack(x)))
            observed = np.stack([client.decode(y) for y in values])
            np.testing.assert_allclose(observed, run(pack(x)), atol=1e-6, rtol=0)
            data[name]["encrypted_replay"] = dict(input=pack(x).tolist(),
                expected_Q=reference(x)[0].tolist(), actual_Q=observed[0].tolist())
    return data


def audit_probes(path):
    """Recompute exact controls without creating any new encryption keys."""
    data = json.loads(path.read_text())
    replay = data["blocked_unmasked"].pop("encrypted_replay")
    if data != probes(encrypted=False):
        raise ValueError("negative controls or witnesses changed")
    # Token zero has a unit coordinate. Token one has only zeros.
    if replay["input"] != [1, 0, 0, 0, 0, 0, 0, 0] or replay["expected_Q"] != [1, 5, 9, 13, 0, 0, 0, 0]:
        raise ValueError("unexpected witness input or reference")
    got = np.asarray(replay["actual_Q"])
    if got.shape != (8,) or not np.allclose(got, [1, 0, 0, 0, 0, 5, 9, 13], atol=1e-6, rtol=0):
        raise ValueError("incorrect encrypted witness replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/verification.json")
    path = Path(parser.parse_args().output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(probes(), indent=2) + "\n")
