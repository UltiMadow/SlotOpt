"""A straight-line circuit. Register 0 is the sole encrypted input."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real


@dataclass(frozen=True, slots=True)
class Op:
    kind: str
    args: tuple[int, ...]
    shift: int = 0
    weights: tuple = ()


@dataclass(frozen=True)
class Counts:
    rotations: int
    offsets: tuple[int, ...]
    products: int
    masks: int
    additions: int
    peak_live: int
    depth: int
    squares: int = 0


@dataclass(frozen=True)
class Program:
    width: int
    ops: tuple[Op, ...]
    outputs: tuple[int, ...]

    def __post_init__(self):
        if type(self.width) is not int or self.width < 1 or not self.outputs:
            raise ValueError("positive width and at least one output required")
        for i, op in enumerate(self.ops, 1):
            if op.kind not in ("add", "mul", "mask", "rotate", "square"):
                raise ValueError(f"unknown operation {op.kind}")
            if op.kind not in ("mul", "mask") and op.weights:
                raise ValueError("unexpected plaintext")
            if op.kind != "rotate" and op.shift != 0:
                raise ValueError("unexpected shift")
            if len(op.args) != (2 if op.kind == "add" else 1):
                raise ValueError("wrong operand count")
            if any(type(a) is not int or not 0 <= a < i for a in op.args):
                raise ValueError("operand must reference a previous register")
            if op.kind in ("mul", "mask"):
                if len(op.weights) != self.width:
                    raise ValueError("wrong plaintext width")
                if any(not isinstance(w, Real) or not isfinite(w) for w in op.weights):
                    raise ValueError("finite real weights required")
                if op.kind == "mask" and any(w not in (0, 1) for w in op.weights):
                    raise ValueError("mask must be binary")
            if op.kind == "rotate" and not (type(op.shift) is int and 0 < op.shift < self.width):
                raise ValueError("invalid rotation")
        if any(type(i) is not int or not 0 <= i <= len(self.ops) for i in self.outputs):
            raise ValueError("invalid output register")

    def schedule(self):
        """Return registers to release after each instruction, keeping outputs live."""
        last = [-1] * (len(self.ops) + 1)
        for i, op in enumerate(self.ops):
            for a in op.args:
                last[a] = i
        for i in self.outputs:
            last[i] = len(self.ops)
        dead = [[] for _ in self.ops]
        for reg, i in enumerate(last):
            if i < 0:
                raise ValueError(f"unused register {reg}")
            if i < len(self.ops):
                dead[i].append(reg)
        return dead

    def depths(self):
        depths = [0]
        for op in self.ops:
            depths.append(max(depths[i] for i in op.args)
                          + int(op.kind in ("mul", "mask", "square")))
        return tuple(depths)

    def counts(self):
        shifts = [o.shift for o in self.ops if o.kind == "rotate"]
        live = peak = 1
        for dead in self.schedule():
            peak = max(peak, live + 1)
            live += 1 - len(dead)
        kinds = [o.kind for o in self.ops]
        return Counts(len(shifts), tuple(sorted(set(shifts))), kinds.count("mul"),
                      kinds.count("mask"), kinds.count("add"), peak, max(self.depths()),
                      kinds.count("square"))


class Builder:
    """Register IDs make sharing explicit. Identical instructions may remain distinct."""
    x = 0

    def __init__(self, width):
        if type(width) is not int or width <= 0:
            raise ValueError("positive integer width required")
        self.width = width
        self.ops = []

    def _append(self, op):
        self.ops.append(op)
        return len(self.ops)

    def rotate(self, x, shift):
        if not isinstance(shift, Integral):
            raise ValueError("integer shift required")
        k = int(shift) % self.width
        return self._append(Op("rotate", (x,), k)) if k else x

    def mul(self, x, weights, *, mask=False):
        return self._append(Op("mask" if mask else "mul", (x,), weights=tuple(weights)))

    def add(self, x, y):
        return self._append(Op("add", (x, y)))

    def square(self, x):
        return self._append(Op("square", (x,)))

    def finish(self, *outputs):
        plan = Program(self.width, tuple(self.ops), tuple(outputs))
        plan.schedule()
        return plan
