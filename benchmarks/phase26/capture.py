"""Regenerate the pinned development sample in a dedicated interpreter."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.phase23.collect import check_rotom
from benchmarks.phase23.design import ROOT, WHEEL, CONFIG, canonical, samples
from benchmarks.phase23.extract import ids, run, serial, translate
from benchmarks.phase23.sources import build
from .cases import CFG, affine_source, archived, pinned


def capture_bias(row):
    from assignment.assignment import LayoutAssignment
    from backends.toy import Toy, _toy_post_order
    from ir.he import HEOp
    from lower.lower import Lower
    from tests.test_util import get_default_args
    from util.layout_util import apply_layout

    term, inputs, width, _ = build(row)
    args = get_default_args()
    args.n, args.rolls, args.backend, args.skip_toy_eval_checks = width, False, "toy", True
    kernel = LayoutAssignment(term, args).run()
    lower = Lower(kernel)
    lower.lower()
    lower.opt()
    root, = lower.env[kernel].values()
    if root.op != HEOp.ADD or any(len(items) != 1 for k, items in lower.env.items() if k.layout.secret):
        raise ValueError("expected a terminal single-ciphertext addition")
    left, right = root.cs
    if not left.secret:
        left, right = right, left
    if not left.secret or right.secret:
        raise ValueError("expected a single secret operand")
    toy = Toy(lower.env, inputs, args)
    for t in _toy_post_order(root):
        toy.env[t] = toy.eval(t)
    graph, packed, _ = translate(left, lower.env, toy, args, inputs)
    target = serial(graph)
    data = np.asarray(toy.env[right]).ravel()
    if data.size != width or not np.isfinite(data).all() or not np.array_equal(data, np.floor(data)):
        raise ValueError("unsupported public addition")
    target["ops"].append(["add_plain", target["outputs"][0], list(map(int, data))])
    target["outputs"] = [len(target["ops"])]
    x, y = inputs.values()
    # Do not reuse the old (2,0,1) NumPy permutation for this example.
    ref = {"sum then add": x.sum(0), "slice then add": x[:, ::2, :],
           "permute then add": x.transpose(1, 2, 0)}[row["template"]]+y
    np.testing.assert_array_equal(ref, term.eval(inputs))
    output = ids(apply_layout(np.arange(1, ref.size+1).reshape(ref.shape), kernel.layout), ref.size)
    src = affine_source(row["template"], packed, output, list(map(int, y.ravel())))
    np.testing.assert_array_equal([0 if s == "zero" else ref.ravel()[s] for s in output],
                                  np.asarray(toy.env[root]).ravel())
    return dict(source=src, program=target, layout=kernel.layout.layout_str())


def capture():
    from benchmarks.rotom_relayout import samples as conversions, exercise, Unsupported, REVISION

    pinned()
    check_rotom()
    if REVISION != CFG["rotom"] or CONFIG["rotom"] != REVISION:
        raise ValueError("revision mismatch")
    sys.path[:0] = [str(ROOT.resolve()), str(WHEEL.resolve())]
    old = {r["group"]: r for r in json.loads(Path("results/phase22/external.json").read_text())
           if r["edit"] == "original"}
    converted = []
    for i, params in enumerate(conversions()):
        key = "rotom-"+str(i)
        try:
            case, plan = exercise(*params)
        except Unsupported as exc:
            if str(exc) != old[key]["detail"]:
                raise
            converted.append(dict(name=key, reason=str(exc)))
        else:
            if old[key]["program"] != plan.program_id:
                raise ValueError("conversion changed")
            converted.append(dict(name=key, case=case))

    frame = {row["id"]:row for row in samples() if row["split"] == "dev"}
    matched, affines = [], {}
    for previous in archived():
        row = frame[previous["id"]]
        if previous["status"] == "EXACT":
            now = run(row, CFG["rolls"], previous["form"])
            # JSON converts origin register keys to strings.
            if json.loads(canonical(now)) != previous:
                raise ValueError("recompilation mismatch: "+row["id"])
            matched.append(row["id"])
        if row["template"] in CFG["bias"]:
            affines[row["id"]] = capture_bias(row)
    if len(matched) != 87 or len(affines) != 3 or len(converted) != 39:
        raise ValueError("unexpected external sample size")
    return dict(rotom=REVISION, conversion=converted, matched=matched, affine=affines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    with redirect_stdout(io.StringIO()):
        data = capture()
    with args.dest.open("x") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print("Recompiled", len(data["matched"]), "archived circuits,",
          len(data["affine"]), "new affine imports and", len(data["conversion"]), "relayout trials.")
