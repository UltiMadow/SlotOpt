"""Local checked dispatch for the pinned OpenFHE FLEXIBLEAUTOEXT configuration.

The evaluator has no decryption interface. This checks Python-level dataflow,
not execution by an untrusted service or the implementation of OpenFHE.
"""

from dataclasses import dataclass, field
from math import isclose

from .bridge import VerifiedPlan
from .runtime import Prepared


@dataclass(frozen=True, slots=True)
class Step:
    reg: int
    op: str
    args: tuple[int, ...]
    shift: int
    fast: bool
    level: int
    scale_degree: int
    scale: float


@dataclass(frozen=True, slots=True)
class Run:
    outputs: tuple = field(repr=False)
    ids: tuple[str, str, str]
    steps: tuple[Step, ...]
    registers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Wire:
    reg: int
    ct: object


class _Encoder:
    """Bind the actual plaintext handles to verified program positions."""

    def __init__(self, graph, evaluator):
        self.backend = evaluator
        self.constants = [None] * len(graph.ops)
        self.pending = iter((i, op.weights) for i, op in enumerate(graph.ops) if op.weights)

    def encode(self, vector):
        i, weights = next(self.pending)
        if vector is not weights:
            raise ValueError(f"r{i+1}: encoding a different plaintext")
        pt = self.backend.encode(vector)
        self.constants[i] = pt
        return pt


class _Dispatch:
    """Observe actual calls made by the shared interpreter before forwarding."""

    def __init__(self, runner, ct):
        self.run = runner
        self.backend = runner._backend
        self.steps = []
        self.input = self._record(ct, "input", ())

    def _record(self, ct, kind, args, shift=0, fast=False):
        r = len(self.steps)
        if (ct.GetCryptoContext() != self.backend.cc or ct.GetKeyTag() != self.run._key
                or ct.GetSlots() != self.run._graph.width):
            raise ValueError(f"r{r}: wrong CKKS context, key or slot count")
        level, degree, scale = ct.GetLevel(), ct.GetNoiseScaleDeg(), ct.GetScalingFactor()
        if (level != self.run._depths[r] or degree != 2
                or not isclose(scale, self.run._scales[level], rel_tol=1e-12)):
            raise ValueError(f"r{r}: unexpected level or scale ({level}, {degree}, {scale})")
        self.steps.append(Step(r, kind, args, shift, fast, level, degree, scale))
        return _Wire(r, ct)

    def _expect(self, kind, args, shift=0, pt=None):
        r = len(self.steps)
        if r > len(self.run._graph.ops):
            raise ValueError("extra instruction after program end")
        op = self.run._graph.ops[r-1]
        if (op.kind, op.args, op.shift) != (kind, args, shift):
            raise ValueError(f"r{r}: unexpected dispatch {kind} {args} shift={shift}")
        if pt is not self.run._constants[r-1]:
            raise ValueError(f"r{r}: wrong encoded plaintext")

    def square(self, x):
        args = (x.reg,)
        self._expect("square", args)
        return self._record(self.backend.square(x.ct), "square", args)

    def add(self, x, y):
        args = (x.reg, y.reg)
        self._expect("add", args)
        return self._record(self.backend.add(x.ct, y.ct), "add", args)

    def mul(self, x, pt):
        # Masks and plaintext products call the same backend primitive.
        r = len(self.steps)
        if r > len(self.run._graph.ops) or pt is None:
            raise ValueError("unexpected plaintext multiplication")
        kind = self.run._graph.ops[r-1].kind
        if kind not in ("mask", "mul"):
            raise ValueError(f"r{r}: unexpected multiplication")
        args = (x.reg,)
        self._expect(kind, args, pt=pt)
        return self._record(self.backend.mul(x.ct, pt), kind, args)

    def rotate(self, x, k):
        args = (x.reg,)
        self._expect("rotate", args, k)
        return self._record(self.backend.rotate(x.ct, k), "rotate", args, k)

    def precompute(self, x):
        return x, self.backend.precompute(x.ct)

    def fast_rotate(self, x, k, digits):
        source, precomputed = digits
        if source is not x:
            raise ValueError("hoisted digits belong to another source")
        args = (x.reg,)
        self._expect("rotate", args, k)
        return self._record(self.backend.fast_rotate(x.ct, k, precomputed),
                            "rotate", args, k, True)

    def finish(self, wires):
        graph = self.run._graph
        if len(self.steps) != len(graph.ops)+1:
            raise ValueError("incomplete execution")
        registers = tuple(w.reg for w in wires)
        if registers != graph.outputs:
            raise ValueError("wrong output registers or order")
        return Run(tuple(w.ct for w in wires), self.run._ids, tuple(self.steps), registers)


class CheckedRunner:
    """Client prepares the session once. Subsequent calls require only a ciphertext."""

    __slots__ = ("_graph", "_ids", "_backend", "_key", "_depths", "_scales",
                 "_constants", "_runner")

    def __init__(self, plan, client):
        if type(plan) is not VerifiedPlan:
            raise TypeError("expected a verified plan")
        if client.cc.GetScalingTechnique().name != "FLEXIBLEAUTOEXT":
            raise ValueError("unsupported CKKS scaling mode")
        graph = plan.graph
        client.ensure_keys(graph)
        self._graph, self._ids = graph, plan.ids
        self._backend = client.evaluator
        self._key = client.keys.publicKey.GetKeyTag()
        self._depths = graph.depths()
        # Pinned FLEXIBLEAUTOEXT uses a distinct initial factor and scale
        # degree two. Keep this profile explicit and fail on differing metadata.
        factor = client.cc.GetScalingFactorReal
        self._scales = (factor(0)*factor(1), *(factor(i)**2 for i in range(1, client.depth+1)))
        encoder = _Encoder(graph, self._backend)
        self._runner = Prepared(graph, encoder)
        if next(encoder.pending, None) is not None:
            raise ValueError("missing plaintext encoding")
        self._constants = tuple(encoder.constants)

    def __call__(self, ciphertext, *, hoist=True):
        if self._runner.program is not self._graph:
            raise ValueError("prepared program changed")
        dispatch = _Dispatch(self, ciphertext)
        wires = self._runner._run(dispatch.input, dispatch, hoist)
        return dispatch.finish(wires)
