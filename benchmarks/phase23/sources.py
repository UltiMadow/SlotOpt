"""Trusted fixtures for pinned Rotom. Independent logical polynomial evaluation."""

import ast
from dataclasses import dataclass
from math import prod
from functools import lru_cache
import runpy

import numpy as np

from benchmarks.polynomials import plus, times
from .design import check, CONFIG, ROOT


@lru_cache
def upstream():
    # Load only the two fixture definitions from this hash-pinned test module.
    # This avoids running its pytest entry points or importing training packages.
    path = ROOT / "tests/test_unary_from_spec.py"
    check(path, "rotom_cases")
    tree = ast.parse(path.read_bytes())
    tree.body = [a for a in tree.body if isinstance(a, ast.Assign)
                 and getattr(a.targets[0], "id", None) in ("RANK3", "CASES")]
    ns = {}
    exec(compile(tree, str(path), "exec"), ns)
    cases = ns["CASES"]
    if list(cases) != CONFIG["unary"]:
        raise ValueError("upstream case inventory changed")
    return cases


def combine(name, h, half):
    if name == "sum":
        return h
    if name == "slice":
        return h[0:half:1, :]
    if name == "square_slice":
        return (h*h)[0:half:1, :]
    if name == "split_add":
        return h[0:half:1, :]+h[half:2*half:1, :]
    if name == "residual_slice":
        return (h+h*h)[0:half:1, :]
    if name == "reduce_again":
        return h.sum(0)
    raise ValueError("reserved or unknown grid template")


def via_split(name, h, half):
    # E.g. [4, B] -> [B, 2, 2] -> [B, 2] -> [2, B].
    if name == "square_slice":
        h = h*h
    if name == "residual_slice":
        h = h+h*h
    t = h.transpose().reshape(1, {1: 2, 2: half})
    y = t[:, 0, :]
    if name == "split_add":
        y = y+t[:, 1, :]
    return y.transpose()


def via_integer(name, h, b):
    if name == "square_slice":
        h = h*h
    if name == "residual_slice":
        h = h+h*h
    v = h[0]+h[1] if name == "split_add" else h[0]
    return v.reshape(0, {0: 1, 1: b})


def build(row, form="original"):
    """Return the expression, inputs, width, and an oracle independent of lowering."""
    from frontends.tensor import TensorTerm

    if row["split"] != "dev":
        raise ValueError("held-out template")
    name, group = row["template"], row["group"]
    if group == "native":
        path = ROOT / f"benchmarks/rotom_benchmarks/convolution/{name}.py"
        return (*runpy.run_path(str(path))[name](), None)
    if group == "unary":
        expr, shapes = upstream()[name]
        width = 64
        ref = expr
        if name == "reshape then sum":
            ref = lambda x: x.reshape(4, 2, 4).sum(1)
        elif name == "permute then add":
            ref = lambda x, y: x.transpose(2, 0, 1)+y
        elif name.startswith("product"):
            ref = None
    elif group == "regression":
        width = int(name.split("-")[-1]) if name.startswith("sum") else 256
        if name == "multi-slice":
            shapes = [(2, 8, 8)]
            expr = lambda x: x[:, ::2, 1::2]
        else:
            shapes = [(4, 8, 8)]
            axis = int(name[3])
            expr = lambda x: x.sum(axis).sum(1)
        ref = expr
    else:
        n, g, b = row["n"], row["g"], row["batch"]
        width, shapes = n*b, [(n//g, g, b)]
        expr = lambda x: combine(name, x.sum(1), n//g//2)
        ref = expr
        if form == "integer-index":
            if n//g != 2:
                raise ValueError("one-row rescue only")
            expr = lambda x: via_integer(name, x.sum(1), b)
        if form == "split-index":
            expr = lambda x: via_split(name, x.sum(1), n//g//2)
    rng = np.random.default_rng(0 if group == "unary" else CONFIG["seed"])
    inputs = {f"t{i}": rng.integers(-4, 5, size=s).astype(float) for i, s in enumerate(shapes)}
    xs = [TensorTerm.Tensor(k, list(v.shape), i == 0) for i, (k,v) in enumerate(inputs.items())]
    return expr(*xs), inputs, width, ref


@dataclass
class Poly:
    terms: dict

    @staticmethod
    def wrap(v):
        if isinstance(v, Poly):
            return v
        if int(v) != v:
            raise ValueError("nonintegral reference coefficient")
        return Poly({(): int(v)} if v else {})

    def __mul__(self, other):
        return Poly(times(self.terms, self.wrap(other).terms))

    def __add__(self, other):
        return Poly(plus(self.terms, self.wrap(other).terms))

    __radd__ = __add__
    __rmul__ = __mul__


def expected(ref, inputs, output):
    x, *plain = inputs.values()
    variables = np.array([Poly({(j,): 1}) for j in range(prod(x.shape))], dtype=object)
    values = np.asarray(ref(variables.reshape(x.shape), *plain), dtype=object).ravel()
    return [[{} if i == "zero" else Poly.wrap(values[i]).terms for i in output]]
