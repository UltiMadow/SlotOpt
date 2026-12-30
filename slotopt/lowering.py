"""Shared untrusted adapters for exporting v1 target instructions and labels."""

import json

import numpy as np

from .compiler import lower_projections
from .ir import Builder


def write_case(path, case):
    path.mkdir(parents=True, exist_ok=False)
    files = []
    for name, doc in zip(("source", "program", "witness"), case, strict=True):
        filename = path / (name + ".json")
        filename.write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n",
                            encoding="utf-8")
        files.append(filename)
    return files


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
