"""Prepare constants once and run each instruction exactly once per call."""

import numpy as np


class Plain:
    def encode(self, v):
        return np.asarray(v, dtype=np.float64)

    def rotate(self, x, k):
        return np.roll(x, -k)

    def add(self, x, y):
        return x + y

    def square(self, x):
        return x*x

    def mul(self, x, w):
        return x * w


class Prepared:
    def __init__(self, program, backend):
        self.program = program
        self.backend = backend
        self.dead = program.schedule()
        self.constants = tuple(backend.encode(op.weights) if op.weights else None
                               for op in program.ops)
        rotations = {}
        for i, op in enumerate(program.ops):
            if op.kind == "rotate":
                rotations.setdefault(op.args[0], []).append(i)
        self.last_rotation = {a: uses[-1] for a, uses in rotations.items() if len(uses) > 1}
        self.fast_rotations = sum(len(uses) for uses in rotations.values() if len(uses) > 1)

    def __call__(self, x, *, hoist=False):
        return self._run(x, self.backend, hoist)

    def _run(self, x, backend, hoist):
        """One dispatch loop for direct execution and instrumented backends."""
        if hoist and not (hasattr(backend, "precompute") and hasattr(backend, "fast_rotate")):
            raise ValueError("backend does not support hoisted rotations")
        if isinstance(backend, Plain):
            x = backend.encode(x)
            if x.shape != (self.program.width,):
                raise ValueError("input must be a single vector of program width")
        regs = {0: x}
        digits = {}
        del x
        for i, op in enumerate(self.program.ops):
            a = op.args[0]
            if op.kind == "add":
                regs[i+1] = backend.add(regs[a], regs[op.args[1]])
            elif op.kind == "square":
                regs[i+1] = backend.square(regs[a])
            elif op.kind == "rotate":
                if hoist and a in self.last_rotation:
                    if a not in digits:
                        digits[a] = backend.precompute(regs[a])
                    regs[i+1] = backend.fast_rotate(regs[a], op.shift, digits[a])
                    if i == self.last_rotation[a]:
                        del digits[a]
                else:
                    regs[i+1] = backend.rotate(regs[a], op.shift)
            elif op.kind in ("mask", "mul"):
                regs[i+1] = backend.mul(regs[a], self.constants[i])
            else:
                raise ValueError(f"unsupported operation {op.kind}")
            for reg in self.dead[i]:
                del regs[reg]
        return tuple(regs[i] for i in self.program.outputs)
