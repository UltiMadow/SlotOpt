"""Independent checker for v1 ideal slot programs and v1/v2/v3 witnesses.

Only the source and external interface are trusted. Node numbers and target
registers start at one. Zero names the single input in either namespace.
"""

from dataclasses import dataclass
from math import isfinite

from .contracts import ANY, ZERO, Contract, Value
from .summaries import Summaries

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
    def __init__(self, budget, strategy="paths"):
        self.limit = budget
        self.work = 0
        self.strategy = strategy
        self.memo = None

    def charge(self, n):
        if n > self.limit - self.work:
            raise Unsupported(f"work budget {self.limit} exceeded")
        self.work += n

    def check(self, src, target, witness):
        # Never share cached contributions between validation calls.
        self.memo = Summaries() if self.strategy == "memo" else None
        fields(src, "version", "features", "batch", "input", "nodes", "outputs")
        fields(target, "version", "width", "ops", "outputs")
        fields(witness, "version", "blocks")
        for document, versions in ((src, (1,)), (target, (1,)), (witness, (1, 2, 3))):
            require(integer(document["version"]), "invalid format version")
            if document["version"] not in versions:
                raise Unsupported("unsupported format version")
        self.shared = witness["version"] in (2, 3)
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
                unit_sum = False
                if witness["version"] == 3:
                    fields(block, "end", "slots", "tags", "rule")
                    rule = block["rule"]
                    require(type(rule) is str, "invalid block rule")
                    if rule not in ("default", "sum"):
                        raise Unsupported(f"unsupported rule {rule}")
                    unit_sum = rule == "sum"
                    if unit_sum:
                        require(op == "linear", "sum requires a linear source")
                        require(block["tags"] == [], "sum requires empty tags")
                else:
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
                        if unit_sum:
                            require(all(v in (0, 1) for v in row), "sum requires binary source weights")
                else:
                    m = n
                    require(all(sizes[a] == n for a in args), "shape mismatch")
                out = layout(block["slots"], i, m, batch, width)
                if op == "linear":
                    # A pure relayout may contain no weight instruction. Only
                    # the trusted identity map can use the routing rule.
                    identity = (self.shared and not unit_sum and block["tags"] == [] and m == n and
                                all(v == int(a == b) for a, row in enumerate(matrix)
                                    for b, v in enumerate(row)))
                    self.linear(ends[-1], end, parents[0], inputs[0], out,
                                None if identity else matrix, block["tags"], unit_sum=unit_sum)
                elif self.shared and op == "add":
                    require(block["tags"] == [], "unexpected labels for aligned add")
                    ins = ops[end-1]
                    vector(ins, 3)
                    require(ins[0] == "add" and all(integer(r) and r < end for r in ins[1:]),
                            f"r{end}: expected aligned add")
                    self.used.update(ins[1:])
                    for r, parent, inp in zip(ins[1:], parents, inputs, strict=True):
                        self.linear(ends[-1], r, parent, inp, out, None, [])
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

    def ancestry(self, end, parent, memo=None):
        """Reconstruct a consumer's slice, stopping only at its declared input."""
        pending, seen = [end], set()
        while pending:
            r = pending.pop()
            if r == parent or r in seen:
                continue
            self.charge(1)
            if memo is not None and (parent, r) in memo.slices:
                # This whole unweighted slice was already checked and marked
                # used, back to this exact input boundary, in this snapshot.
                memo.slice_hits += 1
                continue
            require(parent < r <= len(self.ops), f"r{r}: expected origin r{parent}")
            seen.add(r)
            ins = self.ops[r-1]
            vector(ins, 3)
            for a in ins[1:] if ins[0] == "add" else ins[1:2]:
                require(integer(a) and a < r, f"r{r}: invalid predecessor")
                pending.append(a)
        return sorted(seen)

    def linear(self, start, end, parent, inp, out, matrix, tags, *, unit_sum=False):
        # A route to an add operand must be the identity on logical coordinates.
        route = matrix is None
        require(type(tags) is list, "expected a list of label vectors")
        n = 0 if route else len(matrix[0])
        labels = {}
        memo = self.memo if unit_sum or route else None
        wires = self.ancestry(end, parent, memo) if self.shared else range(start+1, end+1)
        for r in wires:
            ins = self.ops[r-1]
            require(type(ins) is list and ins and type(ins[0]) is str, f"r{r}: invalid opcode")
            kind = ins[0]
            if kind not in ("mul", "mask", "add", "rotate"):
                if kind == "square":
                    raise Invalid(f"r{r}: square inside linear block")
                raise Unsupported(f"r{r}: unknown operation {kind}")
            vector(ins, 3)
            for a in ins[1:] if kind == "add" else ins[1:2]:
                require(integer(a) and (a == parent or (parent if self.shared else start) < a < r),
                        f"r{r}: undeclared or forward edge {a}, expected input r{parent}")
                self.used.add(a)
            if kind == "rotate":
                require(integer(ins[2], 1) and ins[2] < self.width, f"r{r}: invalid rotation")
            elif kind in ("mask", "mul"):
                # Exclude every explicit product, even on paths a mask later kills.
                require(not (unit_sum and kind == "mul"), f"r{r}: explicit mul in sum")
                self.charge(self.width)
                vector(ins[2], self.width)
                if kind == "mask":
                    require(all(number(v) and v in (0, 1) for v in ins[2]), f"r{r}: invalid mask")
                    continue
                require(not route, f"r{r}: weight product in route")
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
        if memo is not None:
            memo.slices.update((parent, r) for r in wires)
        required = [] if route else [{j for j, v in enumerate(row) if v != 0} for row in matrix]
        trail = [] if unit_sum else None
        for s, y in enumerate(out.slots):
            if y is ANY:
                continue
            if memo is not None and memo.matches(self, parent, inp, end, s, y, required, route):
                continue
            seen = set()
            for pos, tag, reg in self.paths(end, s, parent, labels, trail):
                source = inp.slots[pos]
                if source is ZERO:
                    continue
                if unit_sum:
                    # Every live path through rotations, adds and binary masks
                    # has coefficient one. Compare occurrences, not just support.
                    reason = None
                    if source is ANY:
                        reason = "reads ANY"
                    elif y is ZERO:
                        reason = "nonzero path into ZERO"
                    elif source.token != y.token:
                        reason = f"wrong token {source.token}, expected {y.token}"
                    elif source.feature not in required[y.feature]:
                        reason = f"unexpected feature {source.feature} in row {y.feature}"
                    elif source.feature in seen:
                        reason = f"duplicate feature {source.feature} in row {y.feature}"
                    if reason:
                        path = " -> ".join(f"r{r}[{j}]" for r, j in trail)
                        raise Invalid(f"slot {s}, input slot {pos}: {reason} via {path}")
                    seen.add(source.feature)
                    continue
                if source is ANY:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: reads ANY")
                if y is ZERO:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: nonzero path into ZERO")
                if source.token != y.token:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: wrong token")
                col = source.feature
                if route:
                    require(col == y.feature and not seen, f"slot {s}: misaligned route")
                    seen.add(col)
                    continue
                expected = 1 + y.feature*n + col
                if tag != expected:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: expected label {expected}, got {tag}")
                if col in seen:
                    raise Invalid(f"slot {s}, r{reg}, input slot {pos}: duplicate feature {col}")
                seen.add(col)
            if route and y is not ZERO:
                require(seen == {y.feature}, f"slot {s}: missing routed operand")
            elif y is not ZERO:
                missing = required[y.feature] - seen
                if missing:
                    raise Invalid(f"slot {s}: missing feature {min(missing)}")

    def paths(self, end, slot, parent, labels, trail=None):
        # Keep multiplicity even when two paths visit the same register. Save
        # only the current DFS path, unwinding to the fork on the next pop.
        todo = [(end, slot, None, end, 0)]
        while todo:
            self.charge(1)
            r, s, tag, product, depth = todo.pop()
            if trail is not None:
                del trail[depth:]
                trail.append((r, s))
            if r == parent:
                yield s, tag, product
                continue
            kind, a, b = self.ops[r-1]
            if kind == "add":
                todo.append((b, s, tag, product, depth+1))
            elif kind == "rotate":
                s = (s + b) % self.width
            elif b[s] == 0:  # Zero mask or an exactly zero, checked coefficient.
                continue
            elif kind == "mul":
                if tag is not None:
                    raise Unsupported(f"slot {slot}: nested weight products")
                tag, product = labels[r][s], r
            todo.append((a, s, tag, product, depth+1))


def validate(source, program, witness, *, budget=DEFAULT_BUDGET, strategy="paths", stats=None):
    """Replay three JSON data structures. No code from the emitter is called."""
    checker = Checker(budget, strategy)
    try:
        require(integer(budget), "invalid work budget")
        if strategy not in ("paths", "memo"):
            raise Unsupported("unknown checking strategy")
        checker.check(source, program, witness)
    except Invalid as error:
        return Verdict("REJECT", str(error), checker.work)
    except Unsupported as error:
        return Verdict("UNKNOWN", str(error), checker.work)
    finally:
        if stats is not None:
            memo = checker.memo
            stats.update(hits=memo.hits if memo else 0, entries=len(memo.cache) if memo else 0,
                         slice_hits=memo.slice_hits if memo else 0,
                         fallbacks=memo.fallbacks if memo else 0)
    return Verdict("ACCEPT", "all block and output obligations discharged", checker.work)
