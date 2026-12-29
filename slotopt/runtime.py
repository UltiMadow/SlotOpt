"""Prepare constants once and run each instruction exactly once per call."""

import numpy as np


class Plain:
    def encode(self, v):
        return np.asarray(v, dtype=np.float64)

    def rotate(self, x, k):
        return np.roll(x, -k)

    def add(self, x, y):
        return x + y

    def mul(self, x, w):
        return x * w


class Prepared:
    def __init__(self, program, backend):
        self.program = program
        self.backend = backend
        self.dead = program.schedule()
        self.constants = [backend.encode(op.weights) if op.weights else None
                          for op in program.ops]

    def __call__(self, x):
        if isinstance(self.backend, Plain):
            x = self.backend.encode(x)
            if x.shape != (self.program.width,):
                raise ValueError("input must be a single vector of program width")
        regs = {0: x}
        del x
        for i, op in enumerate(self.program.ops):
            a = op.args[0]
            if op.kind == "add":
                regs[i+1] = self.backend.add(regs[a], regs[op.args[1]])
            elif op.kind == "rotate":
                regs[i+1] = self.backend.rotate(regs[a], op.shift)
            else:
                regs[i+1] = self.backend.mul(regs[a], self.constants[i])
            for reg in self.dead[i]:
                del regs[reg]
        return tuple(regs[i] for i in self.program.outputs)
