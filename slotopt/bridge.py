"""Bind v1 validation to an immutable executable IR. No lowering or key generation."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .ir import Op, Program
from .replay import unique
from .validation import DEFAULT_BUDGET, validate


def _decode(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)


def _number(x):
    try:
        if isfinite(float(x)) and float(x) == x:
            return x
    except OverflowError:
        pass
    raise ValueError("constant cannot be represented exactly before CKKS encoding")


def _import(ins):
    kind, a, *tail = ins
    if kind == "rotate":
        return Op(kind, (a,), shift=tail[0])
    if kind in ("mask", "mul"):
        return Op(kind, (a,), weights=tuple(map(_number, tail[0])))
    if kind in ("add", "square"):
        return Op(kind, (a, *tail))
    raise ValueError("no executable instruction")


def _check_round_trip(graph, document):
    if graph.width != document["width"] or list(graph.outputs) != document["outputs"]:
        raise ValueError("executable interface changed")
    for r, (op, original) in enumerate(zip(graph.ops, document["ops"], strict=True), 1):
        restored = [op.kind, *op.args]
        if op.kind == "rotate":
            restored.append(op.shift)
        if op.kind in ("mask", "mul"):
            restored.append(list(op.weights))
        if restored != original:
            raise ValueError(f"r{r}: executable instruction changed")
    graph.schedule()


@dataclass(frozen=True, slots=True, init=False)
class VerifiedPlan:
    """A successful constructor binds exactly one private snapshot.

    The caller controls the trusted source. Optional pinning checks the exact
    source file bytes against a digest obtained independently.
    """

    graph: Program = field(repr=False)
    source_id: str
    program_id: str
    witness_id: str
    work: int
    ends: tuple[int, ...]
    shape: tuple[int, int]
    inputs: tuple = field(repr=False)
    _source: bytes = field(repr=False)

    def __init__(self, source, program, witness, *, budget=DEFAULT_BUDGET, expected_source=None,
                 strategy="paths"):
        files = source, program, witness
        if any(type(data) is not bytes for data in files):
            raise TypeError("expected three immutable byte strings")
        sid, pid, wid = (sha256(data).hexdigest() for data in files)
        if expected_source is not None and expected_source != sid:
            raise ValueError("source digest mismatch")
        src, target, proof = map(_decode, files)
        verdict = validate(src, target, proof, budget=budget, strategy=strategy)
        if verdict.status != "ACCEPT":
            raise ValueError(f"{verdict.status}: {verdict.detail}")
        graph = Program(target["width"], tuple(map(_import, target["ops"])), tuple(target["outputs"]))
        _check_round_trip(graph, target)
        attrs = dict(graph=graph, source_id=sid, program_id=pid, witness_id=wid,
                     work=verdict.work, ends=tuple(b["end"] for b in proof["blocks"]),
                     shape=(src["features"], src["batch"]), inputs=tuple(src["input"]),
                     _source=source)
        for key, value in attrs.items():
            object.__setattr__(self, key, value)

    @classmethod
    def from_files(cls, source, program, witness, **options):
        return cls(*(Path(path).read_bytes() for path in (source, program, witness)), **options)

    @classmethod
    def from_case(cls, case, **options):
        return cls(*(json.dumps(d, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                     for d in case), **options)

    @property
    def ids(self):
        return self.source_id, self.program_id, self.witness_id

    def _input(self, x):
        a = np.asarray(x)
        if a.shape != self.shape or a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
            raise ValueError("expected a finite real feature-by-token input")
        return a.astype(np.float64)

    def pack(self, x):
        """Choose zero for free input slots. Keep every specified copy."""
        a = self._input(x).ravel()
        return np.array([a[k] if type(k) is int else 0.0 for k in self.inputs])

    def reference(self, x):
        """Client-side float64 source semantics, independent of physical instructions."""
        values = [self._input(x)]
        src = _decode(self._source)
        for node in src["nodes"]:
            operands = [values[i] for i in node["args"]]
            if node["op"] == "linear":
                y = np.asarray(node["weights"], dtype=np.float64) @ operands[0]
            elif node["op"] == "square":
                y = np.square(operands[0])
            elif node["op"] == "add":
                y = operands[0] + operands[1]
            else:
                raise ValueError("unsupported source op")
            if not np.all(np.isfinite(y)):
                raise ValueError("non-finite source output")
            values.append(y)
        outputs = []
        for out in src["outputs"]:
            y = values[out["node"]].ravel()
            outputs.append(np.array([y[i] if type(i) is int else 0.0 for i in out["slots"]]))
        return tuple(outputs)
