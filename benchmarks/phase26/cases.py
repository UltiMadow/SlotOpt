"""Recover logical axes independently of emitted slot arithmetic."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.phase23.design import polynomial_digest
from benchmarks.phase24.cases import binary, block, linear, source, upstream
from benchmarks.polynomials import source_maps

CFG = json.loads(Path(__file__).with_name("protocol.json").read_text())
DATA = Path("results/phase26")


def pinned():
    for path, expected in CFG["files"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("previous archive changed: "+path)


def selected():
    with open("results/phase23/cases.csv", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def archived():
    chosen = selected()
    with open("results/phase23/raw.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if row["rolls"] == CFG["rolls"] and row["form"] == chosen[row["id"]]["form"]:
                yield row


def grid(row):
    """Recover SUM, INDEX, square and residual boundaries from the pinned grid."""
    f = row["fixture"]
    template, n, g, batch = row["id"].rsplit("-", 3)
    n, g, batch = int(n), int(g), int(batch)
    groups = n//g
    half = groups//2
    packed, output, target = f["src"]["input"], f["output"], f["target"]
    # The original input shape is [groups, g, batch]. A group starts
    # at its first logical feature. No coefficient is inferred from the tape.
    middle = [((key//batch)//g)*batch+key%batch
              if type(key) is int and key//batch % g == 0 else "zero" for key in packed]
    cut = min(int(r) for r, ops in f["origins"].items() if "SUM" in ops)
    nodes = [linear(0, binary(n, [range(j*g, (j+1)*g) for j in range(groups)]))]
    blocks = [block(cut, middle)]
    end = len(target["ops"])

    def append(node, last, slots, rule="sum"):
        nodes.append(node)
        blocks.append(block(last, slots, rule))

    if template == "reduce_again":
        append(linear(1, [[1]*groups]), end, output)
    elif template == "split_add":
        # Logical shapes are [groups/2, batch] for both disjoint slices.
        for j, last in enumerate((cut+1, end-1)):
            append(linear(1, binary(groups, [{j*half+i} for i in range(half)])), last, output)
        append(dict(op="add", args=[2, 3]), end, output, "default")
    elif template in ("slice", "square_slice", "residual_slice"):
        if template != "slice":
            append(dict(op="square", args=[1]), cut+1, middle, "default")
        if template == "residual_slice":
            append(dict(op="add", args=[1, 2]), cut+2, middle, "default")
        append(linear(len(nodes), binary(groups, [{i} for i in range(half)])), end, output)
    elif template != "sum":
        raise ValueError("unrecognized grid expression")
    src = source(packed, n, batch, nodes, output)
    if polynomial_digest(source_maps(src)) != row["logical"]:
        raise ValueError("independent axis mapping disagrees with logical reference: "+row["id"])
    return src, target, dict(version=3, blocks=blocks)


def affine_source(name, packed, output, bias):
    """The permutation maps input axes 0,1,2 to output axes 2,0,1."""
    x = np.arange(64).reshape(4, 8, 2)
    groups = {"sum then add": x.transpose(1, 2, 0).reshape(-1, 4),
              "slice then add": x[:, ::2, :].reshape(-1, 1),
              "permute then add": x.transpose(1, 2, 0).reshape(-1, 1)}[name]
    return dict(input=packed, weights=binary(64, groups), bias=bias, output=output)


def inventory(capture):
    """Count each logical case once, retaining upstream exclusions."""
    pinned()
    originals = upstream()
    for row in capture["conversion"]:
        yield "conversion", row["name"], row.get("case"), row.get("reason")
    for row in archived():
        key = row["id"]
        if key.startswith(("unary-", "regression-", "native-")):
            group = "upstream"
            case = originals.get(key)
            if key in capture["affine"]:
                a = capture["affine"][key]
                case = (a["source"], a["program"])
        else:
            group = "grid"
            case = grid(row) if row["status"] == "EXACT" else None
        reason = None if case else row.get("reason", row["status"])
        yield group, key, case, reason
