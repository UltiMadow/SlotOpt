"""Export small, reproducible v1 validation problems from the actual linear emitters."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.ffn_layout_probe import down, load_ffn
from slotopt.compiler import Layout, compile_projections, lower_projections
from slotopt.ir import Builder
from slotopt.stacked import compile_stacked_packed


def labels(matrix):
    return np.arange(1, matrix.size + 1).reshape(matrix.shape)


class Export:
    """Untrusted lowering adapter. The checker never imports this module."""

    def __init__(self, width):
        self.program = dict(version=1, width=width, ops=[], outputs=[])
        self.witness = dict(version=1, blocks=[])
        self.ends = [0]

    def cut(self, slots, tags):
        end = len(self.program["ops"])
        self.ends.append(end)
        self.witness["blocks"].append(dict(end=end, slots=list(slots), tags=tags))

    def linear(self, arg, matrix, emit, slots):
        graph, symbolic = emit(matrix), emit(labels(matrix))
        if graph.outputs != (len(graph.ops),) or graph.outputs != symbolic.outputs:
            raise ValueError("expected a single final result")
        ops = self.program["ops"]
        ids = [self.ends[arg]]
        tags = []
        for actual, formal in zip(graph.ops, symbolic.ops, strict=True):
            if (actual.kind, actual.args, actual.shift) != (formal.kind, formal.args, formal.shift):
                raise ValueError("label run changed topology")
            ins = [actual.kind, *(ids[r] for r in actual.args)]
            if actual.kind == "rotate":
                ins.append(actual.shift)
            if actual.kind in ("mul", "mask"):
                ins.append(np.asarray(actual.weights).tolist())
            if actual.kind == "mul":
                tags.append(np.asarray(formal.weights).tolist())
            ops.append(ins)
            ids.append(len(ops))
        self.cut(slots, tags)

    def pointwise(self, kind, args, slots):
        self.program["ops"].append([kind, *(self.ends[a] for a in args)])
        self.cut(slots, [])

    def finish(self, source):
        self.program["outputs"] = [self.ends[out["node"]] for out in source["outputs"]]
        return source, self.program, self.witness


def single(w, batch, baby):
    n = len(w)
    shape = Layout(n, batch, 2*n*batch)
    slots = list(range(n*batch))*2
    source = dict(version=1, features=n, batch=batch, input=slots,
                  nodes=[dict(op="linear", args=[0], weights=w.tolist())],
                  outputs=[dict(node=1, slots=slots.copy())])
    export = Export(shape.slots)
    export.linear(0, w, lambda a: compile_projections([a], shape, baby), slots)
    return export.finish(source)


def split_down(matrix, layout, baby):
    """Mask one tile, broadcast it, apply its square submatrix, then sum."""
    n, stride = layout.n, layout.n*layout.batch
    builder = Builder(layout.slots)
    tiles = np.arange(layout.slots) // stride
    result = None
    for i in range(matrix.shape[1] // n):
        tile = builder.mul(0, (tiles == i).astype(int), mask=True)
        for step in (stride, 2*stride):
            tile = builder.add(tile, builder.rotate(tile, step))
        block = matrix[:, i*n:(i+1)*n]
        part, = lower_projections(builder, tile, [block], layout, baby)
        result = part if result is None else builder.add(result, part)
    return builder.finish(result)


def ffn(w, u, batch, baby, *, residual=False, fork=False, omit_carry=False, split=False):
    """W and U are the trusted, unpadded mathematical matrices.

    The final three-block tile is unspecified at both internal boundaries.
    The rectangular kernel pads its *own* columns with structural zeros.
    """
    h, n = w.shape
    if h not in (3*n, 4*n) or u.shape != (n, h):
        raise ValueError("expected n -> 3n or 4n -> n")
    shape = Layout(n, batch, 4*n*batch)
    periodic = list(range(n*batch))*4
    hidden = list(range(h*batch)) + ["any"]*((4*n-h)*batch)
    nodes = [dict(op="linear", args=[0], weights=w.tolist()),
             dict(op="square", args=[1]), dict(op="linear", args=[2], weights=u.tolist())]
    if residual:
        nodes.append(dict(op="add", args=[0, 3]))
    outputs = [dict(node=len(nodes), slots=periodic.copy())]
    if fork:
        nodes.append(dict(op="square", args=[3]))
        outputs.append(dict(node=len(nodes), slots=periodic.copy()))
    source = dict(version=1, features=n, batch=batch, input=periodic, nodes=nodes, outputs=outputs)
    export = Export(shape.slots)
    export.linear(0, w, lambda a: compile_stacked_packed(a.reshape(-1, n, n), shape, baby), hidden)
    export.pointwise("square", [1], hidden)
    if split:
        if omit_carry:
            raise ValueError("carry mutation applies to the packed kernel only")
        export.linear(2, u, lambda a: split_down(a, shape, baby), periodic)
    else:
        export.linear(2, u, lambda a: down(np.pad(a, ((0, 0), (0, 4*n-h))), batch, baby,
                                           omit_carry=omit_carry), periodic)
    if residual:
        export.pointwise("add", [0, 3], periodic)
    if fork:
        export.pointwise("square", [3], periodic)
    return export.finish(source)


def fixture(n=3, blocks=3, batch=2, baby=2, **options):
    w = np.arange(1, blocks*n*n+1).reshape(-1, n)
    return ffn(w, -w.T, batch, baby, **options)


def bert_case(path):
    return ffn(*load_ffn(path), 8, 11)


def write_case(path, case):
    path.mkdir(parents=True, exist_ok=False)
    files = []
    for name, doc in zip(("source", "program", "witness"), case, strict=True):
        filename = path / (name + ".json")
        filename.write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n",
                            encoding="utf-8")
        files.append(filename)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--omit-carry", action="store_true")
    group.add_argument("--model", type=Path, help="export the pinned BERT FFN instead")
    args = parser.parse_args()
    case = (bert_case(args.model) if args.model else
            fixture(residual=True, fork=True, omit_carry=args.omit_carry))
    write_case(args.directory, case)


if __name__ == "__main__":
    main()
