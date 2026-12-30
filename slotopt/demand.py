"""Conservative slot dependencies. This does not verify a producer's arithmetic."""

from dataclasses import dataclass, replace

from .contracts import ANY, Contract
from .ir import Program


def slot_demand(graph: Program, observed=None):
    """Return demanded slots for every register, including input register 0.

    observed is one iterable per output for a *private intermediate*.
    Public outputs and boundary consumers default to every physical slot.
    """
    graph.schedule()
    if observed is None:
        observed = [range(graph.width)] * len(graph.outputs)
    need = [set() for _ in range(len(graph.ops) + 1)]
    for reg, slots in zip(graph.outputs, observed, strict=True):
        for i in slots:
            if type(i) is not int or not 0 <= i < graph.width:
                raise ValueError(f"invalid observed slot {i}")
            need[reg].add(i)
    for reg in range(len(graph.ops), 0, -1):
        op = graph.ops[reg - 1]
        used = need[reg]
        if op.kind == "rotate":
            need[op.args[0]].update((i + op.shift) % graph.width for i in used)
        elif op.kind in ("mul", "mask"):
            need[op.args[0]].update(i for i in used if op.weights[i] != 0)
        elif op.kind in ("add", "square"):
            for arg in op.args:
                need[arg].update(used)
        else:
            raise ValueError(f"no dependency rule for {op.kind}")
    return tuple(frozenset(group) for group in need)


def input_demand(graph: Program):
    return slot_demand(graph)[0]


def _explain(graph, need, slot):
    """Follow one live use at a time from input to a fully observed output."""
    reg = 0
    path = [f"r0[{slot}]"]
    for target, op in enumerate(graph.ops, 1):
        if reg in graph.outputs:
            break
        if reg not in op.args:
            continue
        if op.kind in ("mul", "mask") and op.weights[slot] == 0:
            continue
        dst = (slot - op.shift) % graph.width if op.kind == "rotate" else slot
        if dst in need[target]:
            reg, slot = target, dst
            path.append(f"{op.kind} r{reg}[{slot}]")
    path.append(f"output {graph.outputs.index(reg)}[{slot}]")
    return " -> ".join(path)


@dataclass(frozen=True)
class Consumer:
    name: str
    graph: Program
    expected: Contract


def check_boundary(produced: Contract, *consumers: Consumer):
    """Check every direct use and return their union of input demands.

    Each consumer supplies its nominal input layout, even where the actual
    producer omits values. A live read needs a definite identity or ZERO.
    ANY on a live read supplies no evidence. Unread slots have no obligations.
    """
    if not consumers:
        raise ValueError("at least one consumer required")
    union = set()
    for consumer in consumers:
        graph, expected = consumer.graph, consumer.expected
        if len(produced.slots) != graph.width or len(expected.slots) != graph.width:
            raise ValueError(f"{consumer.name}: boundary width mismatch")
        need = slot_demand(graph)
        for i in sorted(need[0]):
            actual, required = produced.slots[i], expected.slots[i]
            if required is ANY or actual != required:
                path = _explain(graph, need, i)
                raise ValueError(f"{consumer.name}, slot {i}: expected {required}, "
                                 f"producer promises {actual}. Read path: {path}")
        union.update(need[0])
    return frozenset(union)


def remove_unobserved_mask(graph: Program, reg: int):
    """Remove one binary mask only if no output can observe a cleared position.

    All consumers must be in this graph. Recompute after every edit because
    bypassing a mask can change the demands of its ancestors.
    """
    if type(reg) is not int or not 1 <= reg <= len(graph.ops):
        raise ValueError("invalid mask register")
    mask = graph.ops[reg - 1]
    if mask.kind != "mask":
        raise ValueError(f"r{reg} is not a mask")
    for i in sorted(slot_demand(graph)[reg]):
        if mask.weights[i] == 0:
            raise ValueError(f"r{reg} clears demanded slot {i}")
    ids = [0]
    ops = []
    for old, op in enumerate(graph.ops, 1):
        if old == reg:
            ids.append(ids[mask.args[0]])
        else:
            ops.append(replace(op, args=tuple(ids[arg] for arg in op.args)))
            ids.append(len(ops))
    result = Program(graph.width, tuple(ops), tuple(ids[r] for r in graph.outputs))
    result.schedule()
    return result
