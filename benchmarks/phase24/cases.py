"""Untrusted fixture adapters. The checker does not import any of this module."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.phase23.analysis import decode, erase, masks
from benchmarks.phase23.controls import pair
from benchmarks.phase23.design import polynomial_digest
from benchmarks.phase23.extract import serial
from benchmarks.polynomials import source_maps


DATA = Path("results/phase23")
CONFIG = json.loads(Path(__file__).with_name("protocol.json").read_text())
SUM64 = "unary-sum-twice"
SUM256 = "regression-sum11-256"
WEIGHTED = "unary-sum-then-matmul"


def archive(name):
    raw = (DATA / name).read_bytes()
    if sha256(raw).hexdigest() != CONFIG["archives"][name]:
        raise ValueError("Phase 23 digest mismatch: "+name)
    return raw.decode()


def binary(n, groups):
    return [[int(i in group) for i in range(n)] for group in groups]


def linear(parent, weights):
    return dict(op="linear", args=[parent], weights=weights)


def source(packed, n, batch, nodes, output):
    return dict(version=1, features=n, batch=batch, input=packed, nodes=nodes,
                outputs=[dict(node=len(nodes), slots=output)])


def block(end, slots, rule="sum", tags=None):
    return dict(end=end, slots=slots, rule=rule, tags=[] if tags is None else tags)


def legacy(case):
    """Same evidence, except for the new rule selectors."""
    src, target, w = deepcopy(case)
    for b in w["blocks"]:
        del b["rule"]
    return src, target, dict(version=2, blocks=w["blocks"])


def consecutive(width=64, *, compact=False, batch=1):
    """Build the two logical sums from the original dimensions and axis orders."""
    if (width, batch) not in ((64, 1), (64, 2), (256, 1)):
        raise ValueError("unknown reduction fixture")
    name = SUM64 if width == 64 else SUM256
    data = json.loads(archive(name+".json"))
    f = data["original"]
    prog = data["optimized"] if compact else f["target"]
    if width == 64:
        # X[i,j,k] -> H[j,k] -> Y[k]. Physical order k,j,i.
        first = [{16*i+t for i in range(4)} for t in range(16)]
        second = [{2*j+k for j in range(8)} for k in range(2)]
        expected_in = [16*i+2*j+k for k in range(2) for j in range(8) for i in range(4)]
        promised = {32*k+4*j: 2*j+k for k in range(2) for j in range(8)}
        public = {0: 0, 32: 1}
        cut = 5
        if batch == 2:
            # k becomes the batch lane. The concrete program and slots stay fixed.
            first = [{8*i+j for i in range(4)} for j in range(8)]
            second = [set(range(8))]
    else:
        # X[i,j,k] -> H[i,k] -> Y[i]. Physical order i,k,j.
        first = [{64*i+8*j+k for j in range(8)} for i in range(4) for k in range(8)]
        second = [set(range(8*i, 8*i+8)) for i in range(4)]
        expected_in = [64*i+8*j+k for i in range(4) for k in range(8) for j in range(8)]
        promised = {64*i+8*k: 8*i+k for i in range(4) for k in range(8)}
        public = {64*i: i for i in range(4)}
        cut = 7
    output = [public.get(i, "zero") for i in range(width)]
    if f["src"]["input"] != expected_in or f["output"] != output:
        raise ValueError("unexpected archived interface")
    middle = [promised.get(i, "any" if compact else "zero") for i in range(width)]
    nodes = [linear(0, binary(width//batch, first)), linear(1, binary(len(first), second))]
    src = source(expected_in, width//batch, batch, nodes, output)
    blocks = [block(cut-int(compact), middle), block(len(prog["ops"]), list(output))]
    if polynomial_digest(source_maps(src)) != data["logical"]:
        raise ValueError("wrong logical reduction")
    return src, prog, dict(version=3, blocks=blocks)


def simple_groups(name):
    """Logical references for the other unary operators, before physical packing."""
    x = np.arange(64).reshape(4, 8, 2)
    if name == "unary-sum-over-the-first-dim":
        return x.transpose(1, 2, 0).reshape(-1, 4)
    if name == "unary-sum-over-a-middle-dim":
        return x.transpose(0, 2, 1).reshape(-1, 8)
    if name == "unary-sum-then-transpose":
        return x.transpose(2, 1, 0).reshape(-1, 4)
    if name == "unary-reshape-then-sum":
        return np.arange(32).reshape(4, 2, 4).transpose(0, 2, 1).reshape(-1, 2)
    selection = {
        "unary-slice-with-a-step": x[:, ::2],
        "unary-slice-with-a-start": x[:, 2:6],
        "unary-negative-index": x[-1],
        "regression-multi-slice": np.arange(128).reshape(2, 8, 8)[:, ::2, 1::2],
    }
    return selection[name].reshape(-1, 1)


def weighted(f):
    """SUM -> replicate -> labeled MatMul, with the pinned upstream RNG sequence."""
    rng = np.random.default_rng(0)
    rng.integers(-4, 5, size=(4, 8, 2))
    weights = rng.integers(-4, 5, size=(2, 4))
    first = binary(64, simple_groups("unary-sum-over-the-first-dim"))
    # H[j,k] * W[k,l] contributes to Y[j,l].
    matrix = [[int(weights[t%2, y%4]) if t//2 == y//4 else 0
               for t in range(16)] for y in range(32)]
    labels = [1 + (s//2)*16 + (s//8)*2 + s%2 for s in range(64)]
    middle = [(s//8)*2+s%2 if s%8 < 2 else "zero" for s in range(64)]
    src = source(f["src"]["input"], 64, 1, [linear(0, first), linear(1, matrix)], f["output"])
    proof = [block(5, middle), block(13, list(f["output"]), "default", [labels])]
    return src, f["target"], dict(version=3, blocks=proof)


def upstream():
    pool = {}
    for line in archive("raw.jsonl").splitlines():
        row = json.loads(line)
        name = row["id"]
        if (not name.startswith(("unary-", "regression-")) or row["rolls"]
                or row["form"] != "original" or row["status"] != "EXACT"):
            continue
        f = row["fixture"]
        if name in (SUM64, SUM256):
            case = consecutive(f["target"]["width"])
        elif name == WEIGHTED:
            case = weighted(f)
        else:
            n = f["src"]["features"]
            matrix = binary(n, simple_groups(name))
            src = source(f["src"]["input"], n, 1, [linear(0, matrix)], f["output"])
            b = block(len(f["target"]["ops"]), list(f["output"]))
            case = src, f["target"], dict(version=3, blocks=[b])
        if (case[1] != f["target"] or polynomial_digest(source_maps(case[0])) != row["logical"]
                or name in pool):
            raise ValueError("archive/reference mismatch: "+name)
        pool[name] = case
    if len(pool) != CONFIG["upstream_originals"]:
        raise ValueError("unexpected upstream coverage")
    return pool


def trials(pool):
    """Remove exactly one real mask. Keep the trusted public layout unchanged."""
    for name, (src, prog, witness) in pool.items():
        g = decode(prog)
        for reg in masks(g):
            changed = serial(erase(g, reg))
            proof = deepcopy(witness)
            for b in proof["blocks"]:
                if b["end"] == reg:
                    b["end"] = g.ops[reg-1].args[0]
                    if b is not proof["blocks"][-1]:
                        b["slots"] = ["any" if x == "zero" else x for x in b["slots"]]
                elif b["end"] > reg:
                    b["end"] -= 1
            yield name, reg, (src, changed, proof)


def branch(form):
    """Second output is the sum of all sixteen intermediate features."""
    if form not in ("strict", "unsafe", "repair", "shared"):
        raise ValueError(form)
    src, prog, proof = consecutive(compact=form != "strict")
    ops = prog["ops"]
    x = proof["blocks"][0]["end"]
    if form == "repair":
        ops.append(["mask", x, [1, 0, 0, 0]*16])
        x = len(ops)
    if form == "shared":
        # Reuse the second reduction's partial sums before its public mask.
        x = ops[-1][1]
        steps = (32,)
    else:
        steps = (1, 2, 4, 8, 16, 32)
    for step in steps:
        ops.append(["rotate", x, step])
        ops.append(["add", x, len(ops)])
        x = len(ops)
    ops.append(["mask", x, [1]+[0]*63])
    slots = [0]+["zero"]*63
    src["nodes"].append(linear(1, [[1]*16]))
    src["outputs"].append(dict(node=3, slots=slots))
    prog["outputs"].append(len(ops))
    proof["blocks"].append(block(len(ops), list(slots)))
    return src, prog, proof


def square(mask, *, second=False):
    """Upgrade the existing nonlinear Phase 23 control without changing its target."""
    single, both = pair(mask)
    src, prog, w = single
    w["version"] = 3
    for i, b in enumerate(w["blocks"]):
        b["rule"] = "sum" if i == 0 else "default"
    if second:
        src, prog = both
        w["blocks"].append(block(len(prog["ops"]), [0]*16))
    return src, prog, w
