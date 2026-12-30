"""Independent checker for the fixed-width, ideal slot language (format v1).

Only the source and external interface are trusted. Node numbers and target
registers start at one. Zero names the single input in either namespace.
"""

from dataclasses import dataclass
from math import isfinite

from .contracts import ANY, ZERO, Contract, Value

DEFAULT_BUDGET = 10_000_000


class Invalid(ValueError):
    """A concrete obligation failed."""


class Unsupported(Exception):
    """No proof rule or insufficient resources."""


@dataclass(frozen=True)
class Verdict:
    status: str
    detail: str
    work: int = 0


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def fields(obj, *keys):
    require(type(obj) is dict and obj.keys() == set(keys), f"expected fields {keys}")


def integer(x, low=0):
    return type(x) is int and x >= low


def number(x):
    return type(x) is int or (type(x) is float and isfinite(x))


def vector(v, width):
    require(type(v) is list and len(v) == width, f"expected vector of width {width}")


def layout(raw, node, features, batch, width, *, public=False):
    vector(raw, width)
    slots = []
    covered = set()
    for s, key in enumerate(raw):
        if key == "zero":
            slots.append(ZERO)
        elif key == "any" and not public:
            slots.append(ANY)
        else:
            require(integer(key) and key < features * batch,
                    f"node {node}, slot {s}: invalid coordinate {key!r}")
            slots.append(Value(str(node), *divmod(key, batch)))
            covered.add(key)
    if public:
        require(len(covered) == features * batch, f"node {node}: incomplete public output")
    return Contract(tuple(slots))


class Checker:
    def __init__(self, budget):
        self.limit = budget
        self.work = 0

    def charge(self, n):
        if n > self.limit - self.work:
            raise Unsupported(f"work budget {self.limit} exceeded")
        self.work += n

    def check(self, src, target, witness):
        fields(src, "version", "features", "batch", "input", "nodes", "outputs")
        fields(target, "version", "width", "ops", "outputs")
        fields(witness, "version", "blocks")
        for document in (src, target, witness):
            require(integer(document["version"]), "invalid format version")
            if document["version"] != 1:
                raise Unsupported("unsupported format version")
        width, batch, features = target["width"], src["batch"], src["features"]
        require(all(integer(x, 1) for x in (width, batch, features)), "invalid dimensions")
        nodes, ops, blocks = src["nodes"], target["ops"], witness["blocks"]
        require(type(nodes) is list and nodes and type(ops) is list, "expected graph lists")
        vector(blocks, len(nodes))
        self.charge(width * (len(nodes) + 1) + len(ops))
        self.width, self.ops = width, ops
        self.used = set()
        sizes, ends = [features], [0]
        contracts = [layout(src["input"], 0, features, batch, width)]
        for i, (node, block) in enumerate(zip(nodes, blocks, strict=True), 1):
            try:
                require(type(node) is dict and type(node.get("op")) is str, "invalid node")
                op = node["op"]
                if op not in ("linear", "add", "square"):
                    raise Unsupported(f"unsupported source operation {op}")
                if op == "linear":
                    fields(node, "op", "args", "weights")
                else:
                    fields(node, "op", "args")
                fields(block, "end", "slots", "tags")
                args, end = node["args"], block["end"]
                vector(args, 2 if op == "add" else 1)
                require(all(integer(a) and a < i for a in args), "invalid source edge")
                require(integer(end, ends[-1]+1) and end <= len(ops), "invalid block end")
                n = sizes[args[0]]
                parents = [ends[a] for a in args]
                inputs = [contracts[a] for a in args]
                if op == "linear":
                    matrix = node["weights"]
                    require(type(matrix) is list and matrix, "empty weight matrix")
                    m = len(matrix)
                    self.charge(m*n)
                    for row in matrix:
                        vector(row, n)
                        require(all(map(number, row)), "non-finite or invalid weight")
                else:
                    m = n
                    require(all(sizes[a] == n for a in args), "shape mismatch")
                out = layout(block["slots"], i, m, batch, width)
                if op == "linear":
                    self.linear(ends[-1], end, parents[0], inputs[0], out,
                                matrix, block["tags"])
                else:
                    require(end == ends[-1]+1 and block["tags"] == [],
                            "pointwise block must have one instruction and no labels")
                    self.pointwise(end, op, parents, inputs, out)
                ends.append(end)
                sizes.append(m)
                contracts.append(out)
            except (Invalid, Unsupported) as error:
                raise type(error)(f"node {i}: {error}") from error

        require(ends[-1] == len(ops), "unclaimed target instructions")
        require(type(src["outputs"]) is list and src["outputs"], "missing outputs")
        vector(target["outputs"], len(src["outputs"]))
        for j, (spec, reg) in enumerate(zip(src["outputs"], target["outputs"], strict=True)):
            fields(spec, "node", "slots")
            i = spec["node"]
            require(integer(i) and i < len(ends), f"output {j}: invalid source node")
            require(integer(reg) and reg == ends[i], f"output {j}: expected r{ends[i]}")
            self.charge(width)
            expected = layout(spec["slots"], i, sizes[i], batch, width, public=True)
            for s, (want, got) in enumerate(zip(expected.slots, contracts[i].slots, strict=True)):
                require(want == got, f"output {j}, slot {s}: expected {want}, found {got}")
            self.used.add(reg)
        # All edges go backwards. Every used component must terminate at a public result.
        for reg in range(len(ops)+1):
            require(reg in self.used, f"unused register r{reg}")

    def pointwise(self, end, kind, parents, inputs, output):
        ins = self.ops[end-1]
        vector(ins, 1+len(parents))
        require(ins[0] == kind and all(integer(r) for r in ins[1:]) and ins[1:] == parents,
                f"r{end}: expected {kind} on {parents}, found {ins}")
        self.used.update(parents)
        for s, result in enumerate(output.slots):
            if result is ANY:
                continue
            for reg, inp in zip(parents, inputs, strict=True):
                item = inp.slots[s]
                if result is ZERO:
                    ok = item is ZERO
                else:
                    ok = (isinstance(item, Value) and item.feature == result.feature
                          and item.token == result.token)
                require(ok, f"r{end}, slot {s}: {kind} cannot use {item} from r{reg} for {result}")

    def linear(self, start, end, parent, inp, out, matrix, tags):
        require(type(tags) is list, "expected a list of label vectors")
        n = len(matrix[0])
        labels = {}
        for r in range(start+1, end+1):
            ins = self.ops[r-1]
            require(type(ins) is list and ins and type(ins[0]) is str, f"r{r}: invalid opcode")
            kind = ins[0]
            if kind not in ("mul", "mask", "add", "rotate"):
                if kind == "square":
                    raise Invalid(f"r{r}: square inside linear block")
                raise Unsupported(f"r{r}: unknown operation {kind}")
            vector(ins, 3)
            for a in ins[1:] if kind == "add" else ins[1:2]:
                require(integer(a) and (a == parent or start < a < r),
                        f"r{r}: undeclared or forward edge {a}, expected input r{parent}")
                self.used.add(a)
            if kind == "rotate":
                require(integer(ins[2], 1) and ins[2] < self.width, f"r{r}: invalid rotation")
            elif kind in ("mask", "mul"):
                self.charge(self.width)
                vector(ins[2], self.width)
                if kind == "mask":
                    require(all(number(v) and v in (0, 1) for v in ins[2]), f"r{r}: invalid mask")
                    continue
                require(len(labels) < len(tags), f"r{r}: missing labels")
                row = tags[len(labels)]
                vector(row, self.width)
                labels[r] = row
                for s, (tag, actual) in enumerate(zip(row, ins[2], strict=True)):
                    if not integer(tag) or tag > len(matrix)*n:
                        raise Invalid(f"r{r}, slot {s}: bad label")
                    # 0 is structural zero, positive labels are one-based row-major IDs.
                    expected = matrix[(tag-1)//n][(tag-1) % n] if tag else 0
                    if not number(actual) or actual != expected:
                        raise Invalid(f"r{r}, slot {s}: label {tag} expects {expected}, got {actual}")
        require(len(labels) == len(tags), "extra label vectors")
        required = [{j for j, v in enumerate(row) if v != 0} for row in matrix]
        for s, y in enumerate(out.slots):
            if y is ANY:
                continue
            seen = set()
            for pos, tag, reg in self.paths(end, s, parent, labels):
                source = inp.slots[pos]
                if source is ZERO:
                    continue
                if source is ANY:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: reads ANY")
                if y is ZERO:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: nonzero path into ZERO")
                if source.token != y.token:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: wrong token")
                col = source.feature
                expected = 1 + y.feature*n + col
                if tag != expected:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: expected label {expected}, got {tag}")
                if col in seen:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: duplicate feature {col}")
                seen.add(col)
            if y is not ZERO:
                missing = required[y.feature] - seen
                if missing:
                    raise Invalid(f"slot {s}: missing feature {min(missing)}")

    def paths(self, end, slot, parent, labels):
        # Keep multiplicity even when two paths visit the same register.
        todo = [(end, slot, None, end)]
        while todo:
            self.charge(1)
            r, s, tag, product = todo.pop()
            if r == parent:
                yield s, tag, product
                continue
            kind, a, b = self.ops[r-1]
            if kind == "add":
                todo.append((b, s, tag, product))
            elif kind == "rotate":
                s = (s + b) % self.width
            elif b[s] == 0:  # Zero mask or an exactly zero, checked coefficient.
                continue
            elif kind == "mul":
                if tag is not None:
                    raise Unsupported(f"slot {slot}: nested weight products")
                tag, product = labels[r][s], r
            todo.append((a, s, tag, product))


def validate(source, program, witness, *, budget=DEFAULT_BUDGET):
    """Replay three JSON data structures. No code from the emitter is called."""
    checker = Checker(budget)
    try:
        require(integer(budget), "invalid work budget")
        checker.check(source, program, witness)
    except Invalid as error:
        return Verdict("REJECT", str(error), checker.work)
    except Unsupported as error:
        return Verdict("UNKNOWN", str(error), checker.work)
    return Verdict("ACCEPT", "all block and output obligations discharged", checker.work)
