"""Untrusted, bounded proposals for the last sum of a checked v3 program.

Occurrences are logical feature/token IDs on one fixed parent boundary.
There are no calls to the polynomial oracle or to a benchmark generator.
"""

from collections import defaultdict
from dataclasses import dataclass

from .ir import Op, Program


@dataclass
class ProbeBudget:
    limit: int
    used: int = 0
    truncated: bool = False

    def take(self):
        if self.used >= self.limit:
            self.truncated = True
            return False
        self.used += 1
        return True


def combine(left, right):
    # Duplicate coordinates can never contribute to a binary row later.
    # Represent them by an unusable value, never silently discard duplicates.
    if left is None or right is None or not left.isdisjoint(right):
        return None
    return left | right


def summaries(graph, boundary, slots, cut):
    """Keep only registers derived entirely from the selected logical parent."""
    values = {boundary: [frozenset([key]) if type(key) is int else
                         frozenset() if key == "zero" else None for key in slots]}
    for r in range(boundary+1, cut+1):
        op = graph.ops[r-1]
        if not all(a in values for a in op.args):
            continue
        vec = values[op.args[0]]
        if op.kind == "rotate":
            values[r] = vec[op.shift:] + vec[:op.shift]
        elif op.kind == "mask":
            values[r] = [v if k else frozenset() for v, k in zip(vec, op.weights, strict=True)]
        elif op.kind == "add":
            values[r] = [combine(x, y) for x, y in zip(vec, values[op.args[1]], strict=True)]
    return values


def wanted(node, batch, slots):
    rows = node["weights"]
    result = {}
    for i, key in enumerate(slots):
        if type(key) is int:
            row, token = divmod(key, batch)
            result[i] = frozenset(j*batch+token for j, w in enumerate(rows[row]) if w)
    return result


def tree_steps(layout, goals, width):
    """An aligned doubling tree requires a common arithmetic progression."""
    positions = defaultdict(list)
    for i, key in enumerate(layout):
        if type(key) is int:
            positions[key].append(i)
    stride = None
    for slot, terms in goals.items():
        n = len(terms)
        if n < 2 or n & (n-1) or any(len(positions[x]) != 1 for x in terms):
            return
        offsets = sorted((positions[x][0]-slot) % width for x in terms)
        d = offsets[1]
        if offsets != [i*d for i in range(n)] or stride not in (None, (n, d)):
            return
        stride = n, d
    if stride:
        n, d = stride
        steps = tuple(d << i for i in range(n.bit_length()-1))
        yield steps
        if len(steps) > 1:
            yield steps[::-1]


def common_key(op):
    return (op.kind, tuple(sorted(op.args)), op.shift) if op.kind == "add" else op


def build(graph, cut, start, steps, goals, reusable):
    """Replace only the terminal slice. Public masking is always explicit."""
    ops = list(graph.ops[:cut])
    existing = {common_key(ops[r-1]): r for r in reusable if r and r <= cut}

    def emit(op):
        key = common_key(op)
        if key in existing:
            return existing[key]
        ops.append(op)
        return len(ops)

    value = start
    for shift in steps:
        rotated = emit(Op("rotate", (value,), shift))
        value = emit(Op("add", (value, rotated)))
    keep = tuple(int(i in goals) for i in range(graph.width))
    if not all(keep):
        ops.append(Op("mask", (value,), weights=keep))
        value = len(ops)
    if value <= cut or value != len(ops):
        return None
    outputs = tuple(value if r == len(graph.ops) else r for r in graph.outputs)
    return Program(graph.width, tuple(ops), outputs)


def propose(src, proof, graph, probes, *, reuse="semantic"):
    """Try common subexpressions first, then exact one-rotation covers.

    'tree' allows syntactic sharing but no semantic lookup. 'none' disables
    cross-branch reuse in generated structures. Neither changes the fallback.
    """
    blocks = proof["blocks"]
    if blocks[-1]["rule"] != "sum":
        return
    last = src["nodes"][-1]
    parent, = last["args"]
    layout = blocks[parent-1]["slots"] if parent else src["input"]
    boundary = blocks[parent-1]["end"] if parent else 0
    cut = blocks[-2]["end"] if len(blocks) > 1 else 0
    goals = wanted(last, src["batch"], blocks[-1]["slots"])
    if not goals or not all(goals.values()):
        return
    values = summaries(graph, boundary, layout, cut)
    # Only reuse instructions strictly after the logical parent.
    usable = set(values) - {boundary} if reuse != "none" else set()
    for steps in tree_steps(layout, goals, graph.width):
        if not probes.take():
            return
        g = build(graph, cut, boundary, steps, goals, usable)
        if g:
            yield "tree", boundary, steps, g

    if reuse != "semantic":
        return
    # A fixed shift must work for *every* nonpadding destination.
    for reg in sorted(usable, reverse=True):
        table = values[reg]
        for shift in range(graph.width):
            if not probes.take():
                return
            def terms(i):
                left = table[i]
                return combine(left, table[(i+shift) % graph.width]) if shift else left
            if all(terms(i) == goal for i, goal in goals.items()):
                steps = (shift,) if shift else ()
                g = build(graph, cut, reg, steps, goals, usable)
                if g:
                    yield "cover", reg, steps, g
