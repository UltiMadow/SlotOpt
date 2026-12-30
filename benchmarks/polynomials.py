"""Independent, exact oracle for small trusted fixtures only.

Expand each returned scalar into a sparse multivariate polynomial. This
module uses neither witness data nor the validator, compiler or runtime.
"""

from fractions import Fraction
from math import prod


def plus(a, b):
    result = a.copy()
    for key, value in b.items():
        result[key] = result.get(key, 0) + value
        if result[key] == 0:
            del result[key]
    return result


def times(a, b):
    result = {}
    for x, vx in a.items():
        for y, vy in b.items():
            key = tuple(sorted(x+y))
            result[key] = result.get(key, 0) + vx*vy
    return {key: value for key, value in result.items() if value}


def scale(weight, p):
    factor = Fraction(weight) if type(weight) is float else weight
    return {k: factor*v for k, v in p.items()} if factor else {}


def variables(count):
    return [{(i,): 1} for i in range(count)]


def source_maps(src):
    batch = src["batch"]
    vals = [variables(src["features"]*batch)]
    for node in src["nodes"]:
        args = [vals[i] for i in node["args"]]
        if node["op"] == "linear":
            out = []
            for row in node["weights"]:
                for lane in range(batch):
                    p = {}
                    for col, w in enumerate(row):
                        p = plus(p, scale(w, args[0][col*batch+lane]))
                    out.append(p)
        elif node["op"] == "add":
            out = [plus(a, b) for a, b in zip(*args, strict=True)]
        elif node["op"] == "square":
            out = [times(p, p) for p in args[0]]
        else:
            raise ValueError("unsupported oracle source")
        vals.append(out)
    return [[{} if s == "zero" else vals[out["node"]][s] for s in out["slots"]]
            for out in src["outputs"]]


def target_maps(src, target):
    count = src["features"]*src["batch"]
    xs = variables(count+len(src["input"]))
    # Repeated values share a variable. Each unconstrained input is independent.
    packed = [{} if p == "zero" else xs[count+i] if p == "any" else xs[p]
              for i, p in enumerate(src["input"])]
    regs = [packed]
    for kind, arg, *tail in target["ops"]:
        a = regs[arg]
        if kind == "rotate":
            k, = tail
            out = a[k:] + a[:k]
        elif kind == "add":
            out = [plus(x, y) for x, y in zip(a, regs[tail[0]], strict=True)]
        elif kind in ("mul", "mask"):
            out = [scale(w, p) for w, p in zip(tail[0], a, strict=True)]
        elif kind == "square":
            out = [times(x, x) for x in a]
        else:
            raise ValueError("unsupported oracle target")
        regs.append(out)
    return [regs[r] for r in target["outputs"]]


def evaluate(p, values):
    return sum(c*prod(values[j] for j in term) for term, c in p.items())


def difference(src, target):
    """First unequal physical output, with a differing coefficient as evidence."""
    for i, (want, got) in enumerate(zip(source_maps(src), target_maps(src, target), strict=True)):
        for s, (a, b) in enumerate(zip(want, got, strict=True)):
            if a != b:
                key = next(k for k in sorted(a.keys() | b.keys()) if a.get(k, 0) != b.get(k, 0))
                return i, s, key, a.get(key, 0), b.get(key, 0)
    return None
