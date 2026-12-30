"""External capture in fresh workers. Selection never reads validation or timing."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import random
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.phase23.collect import check_rotom
from benchmarks.phase23.design import ROOT, WHEEL, CONFIG
from benchmarks.phase23.extract import Unsupported, ids, serial, translate
from slotopt.runtime import Prepared, Plain
from .design import P, H, DATA, file_id, frame, verify, spellings, save


def reference(name, x):
    h = x.sum(1)
    if name == "square_strided_slice":
        return (h*h)[::2, :]
    if name != "residual_two_slices":
        raise ValueError("unknown template")
    r = h+h*h
    mid = len(r)//2
    return r[:mid, :]+r[mid:, :]


def expression(row, form, x):
    half = row["n"]//row["g"]//2
    h = x.sum(1)
    stride = row["template"] == "square_strided_slice"
    v = h*h if stride else h+h*h
    if form == "original":
        return v[::2, :] if stride else v[0:half:1, :]+v[half:2*half:1, :]
    if form == "split-index":
        if stride:
            t = v.transpose().reshape(1, {1: half, 2: 2})
            return t[:, :, 0].transpose()
        t = v.transpose().reshape(1, {1: 2, 2: half})
        return (t[:, 0, :]+t[:, 1, :]).transpose()
    if form != "integer-index" or half != 1:
        raise ValueError("invalid spelling")
    y = v[0] if stride else v[0]+v[1]
    return y.reshape(0, {0: 1, 1: row["batch"]})


def attempt(row, form):
    from assignment.assignment import LayoutAssignment
    from lower.lower import Lower
    from backends.toy import Toy
    from tests.test_util import get_default_args
    from util.layout_util import apply_layout
    from frontends.tensor import TensorTerm
    from ir.dim import DimType

    width = row["n"]*row["batch"]
    shape = (row["n"]//row["g"], row["g"], row["batch"])
    random.seed(H["seed"])
    np.random.seed(H["seed"])
    x = np.random.default_rng(H["seed"]).integers(-4, 5, size=shape).astype(float)
    inputs = {"t0": x}
    result = dict(id=row["id"], form=form, stage="frontend")
    start = perf_counter_ns()
    timing = {}
    try:
        term = expression(row, form, TensorTerm.Tensor("t0", list(shape), True))
        args = get_default_args()
        args.backend, args.n, args.rolls = "toy", width, H["rolls"]
        args.skip_toy_eval_checks = True
        result["stage"] = "layout"
        kernel = LayoutAssignment(term, args).run()
        result["layout"] = kernel.layout.layout_str()
        result["stage"] = "lower"
        lower = Lower(kernel)
        lower.lower()
        lower.opt()
        end = perf_counter_ns()
        timing["compile_ns"] = end-start
        result["compiled"] = True
        result["stage"] = "import"
        if any(len(cts) != 1 for k, cts in lower.env.items() if k.layout.secret):
            raise Unsupported("requires multiple ciphertexts")
        root = lower.env[kernel][0]
        toy = Toy(lower.env, inputs, args)
        g, packed, origins = translate(root, lower.env, toy, args, inputs)
        dense = reference(row["template"], x)
        dims = kernel.layout.get_dims()
        if dense.size == 1 and dims and all(d.dim_type == DimType.EMPTY for d in dims):
            output = [0]+["zero"]*(width-1)
        else:
            output = ids(apply_layout(np.arange(1, dense.size+1).reshape(dense.shape),
                                      kernel.layout), dense.size)
        if len(output) != width:
            raise Unsupported("output width")
        result.update(imported=True, target=serial(g), input=packed, output=output,
                      origins={str(r): a for r, a in origins.items()})
        timing["import_ns"] = perf_counter_ns()-end
        result["stage"] = "concrete"
        physical = [0 if i == "zero" else dense.ravel()[i] for i in output]
        encoded = [0 if i == "zero" else x.ravel()[i] for i in packed]
        result["concrete"] = dict(tensor=bool(np.array_equal(term.eval(inputs), dense)),
                                  toy=bool(np.array_equal(np.asarray(toy.env[root]).ravel(), physical)),
                                  replay=bool(np.array_equal(Prepared(g, Plain())(encoded)[0], physical)))
        result["stage"] = "done"
    except Exception as exc:
        result["error"] = type(exc).__name__+": "+str(exc).split("\n")[0][:240]
    timing["elapsed_ns"] = perf_counter_ns()-start
    return result, timing


def worker(index, form):
    cap = P["max_attempt_mib"]*1024**2
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    sys.path[:0] = [str(ROOT.resolve()), str(WHEEL.resolve())]
    row = frame()[index]
    if form not in spellings(row):
        raise ValueError("bad form")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        result, first = attempt(row, form)
        timings = [first]
        if result.get("imported"):
            for _ in range(P["compile_repeats"]-1):
                second, measured = attempt(row, form)
                if result != second:
                    raise AssertionError("unstable lowering: "+row["id"])
                timings.append(measured)
    print(json.dumps([result, timings], allow_nan=False))


def capture(dest):
    verify()
    check_rotom()
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/"attempts.jsonl").open("x") as out, (dest/"compile.jsonl").open("x") as ns:
        for i, row in enumerate(frame()):
            for form in spellings(row):
                try:
                    p = subprocess.run([sys.executable, "-m", "benchmarks.phase27.capture",
                                        "--worker", str(i), "--form", form],
                                       timeout=P["max_attempt_seconds"], text=True, capture_output=True)
                    if p.returncode:
                        raise RuntimeError(p.stderr[-1200:])
                    result, timings = json.loads(p.stdout)
                except subprocess.TimeoutExpired:
                    result = dict(id=row["id"], form=form, stage="timeout", error="worker timeout")
                    timings = []
                print(json.dumps(result, separators=(",", ":")), file=out, flush=True)
                print(json.dumps(dict(id=row["id"], form=form, trials=timings)), file=ns, flush=True)
    save(dest/"capture.json", dict(lock=file_id(DATA/"lock.json"), attempts=file_id(dest/"attempts.jsonl")))
    print("capture complete", file_id(dest/"attempts.jsonl"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", nargs="?", type=Path)
    ap.add_argument("--worker", type=int)
    ap.add_argument("--form")
    args = ap.parse_args()
    if args.worker is not None:
        worker(args.worker, args.form)
    else:
        capture(args.dest)
