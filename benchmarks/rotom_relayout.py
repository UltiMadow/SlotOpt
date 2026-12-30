"""Optional one-ciphertext bridge for pinned Rotom relayouts. No external CKKS."""

import argparse
from itertools import permutations
import json
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.lowering import write_case
from slotopt.runtime import Plain, Prepared
from slotopt.validation import validate


REVISION = "e5823caf010690de425d0729f2f9b4bc4ac4af23"


class Unsupported(ValueError):
    pass


def translate(root, pack, source, target, metadata):
    """Export physical operations by object identity. Keep the actual PACK shift."""
    from ir.he import HEOp

    width = len(source)
    if pack.metadata != metadata or pack.cs[0].num_ct() != 1:
        raise Unsupported("expected the declared single PACK")
    fields = metadata.split()
    if fields[0] != "0" or len(fields) > 2 or (len(fields) == 2 and not fields[1].startswith("rot:")):
        raise Unsupported("unsupported PACK metadata")
    shift = 0 if len(fields) == 1 else int(fields[1][4:]) % width
    packed = source[shift:] + source[:shift]
    registers, ops = {id(pack): 0}, []

    def visit(t):
        if id(t) in registers:
            return registers[id(t)]
        if t.op == HEOp.ROT:
            src = visit(t.cs[0])
            k = int(t.cs[1]) % width
            if not k:
                return src
            ins = ["rotate", src, k]
        elif t.op == HEOp.ADD:
            ins = ["add", visit(t.cs[0]), visit(t.cs[1])]
        elif t.op == HEOp.MUL and t.cs[1].op == HEOp.MASK:
            mask, = t.cs[1].cs
            if len(mask) != width or any(x not in (0, 1) for x in mask):
                raise Unsupported("nonbinary or truncated mask")
            ins = ["mask", visit(t.cs[0]), list(map(int, mask))]
        else:
            raise Unsupported(f"unsupported {t.op.name}")
        ops.append(ins)
        registers[id(t)] = len(ops)
        return len(ops)

    end = visit(root)
    if not end:
        raise Unsupported("empty relayout")
    src = dict(version=1, features=width, batch=1, input=packed,
               nodes=[dict(op="linear", args=[0], weights=np.eye(width, dtype=int).tolist())],
               outputs=[dict(node=1, slots=target)])
    program = dict(version=1, width=width, ops=ops, outputs=[end])
    proof = dict(version=2, blocks=[dict(end=end, slots=target, tags=[])])
    return src, program, proof


def exercise(shape, left, right, kind="ordinary"):
    from backends.toy import Toy
    from frontends.tensor import TensorTerm
    from ir.he import HETerm
    from ir.layout import Layout
    from lower.lower_conversion import lower_relayout

    width = prod(shape)
    n = width//2 if kind == "multiple" else width
    term = TensorTerm.Tensor("x", list(shape), True)

    def layout(order):
        text = "".join(f"[{i}:{shape[i]}:1]" for i in order)
        obj = Layout.from_string(text, n, True)
        obj.term = term
        return obj

    a, b = layout(left), layout(right)
    if a.num_ct() != 1 or b.num_ct() != 1:
        raise Unsupported("multiple ciphertexts")
    metadata = "0 rot:1" if kind == "prepacked" else "0"
    pack = HETerm.pack(a, metadata)
    # Supply the inverse rotation to the actual lowering when PACK is shifted.
    x = pack << -1 if kind == "prepacked" else pack
    root = lower_relayout({0: x}, a, b)[0]
    if kind == "subtract":
        root = root-pack
    # The independent spec uses logical coordinates, never Rotom index utilities.
    ids = np.arange(width).reshape(shape)
    case = translate(root, pack, ids.transpose(left).ravel().tolist(),
                     ids.transpose(right).ravel().tolist(), metadata)
    if validate(*case).status != "ACCEPT" or difference(*case[:2]) is not None:
        raise AssertionError("relayout obligations failed")
    checked = VerifiedPlan.from_case(case)
    run = Prepared(checked.graph, Plain())
    for basis in np.eye(width):
        dense = basis.reshape(shape)
        toy = Toy({}, {"x": dense}, SimpleNamespace(n=n))
        for t in root.post_order():
            toy.env[t] = toy.eval(t)
        out, = run(checked.pack(basis[:, None]))
        np.testing.assert_array_equal(toy.env[pack], checked.pack(basis[:, None]))
        np.testing.assert_array_equal(out, toy.env[root])
        np.testing.assert_array_equal(out, dense.transpose(right).ravel())
    return case, checked


def samples():
    for shape in ((2, 4), (4, 2), (4, 4), (2, 2, 2)):
        for left, right in permutations(permutations(range(len(shape))), 2):
            yield shape, left, right, "ordinary"
    for kind in ("prepacked", "multiple", "subtract"):
        yield (2, 4), (0, 1), (1, 0), kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for shape, left, right, kind in samples():
        row = dict(shape=shape, left=left, right=right, kind=kind)
        try:
            case, plan = exercise(shape, left, right, kind)
            counts = plan.graph.counts()
            row.update(status="ACCEPT", program=plan.program_id, masks=counts.masks,
                       rotations=counts.rotations, additions=counts.additions, basis=prod(shape))
            if kind == "prepacked":
                write_case(args.output / "prepacked", case)
        except Unsupported as error:
            row.update(status="UNSUPPORTED", reason=str(error))
        rows.append(row)
    record = dict(revision=REVISION, cases=rows)
    (args.output / "rotom.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print(len(rows), "attempts,", sum(r["status"] == "ACCEPT" for r in rows), "accepted")


if __name__ == "__main__":
    main()
