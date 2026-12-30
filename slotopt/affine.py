"""Verification only: a binary linear map followed by a public bias.

The trusted input and output maps and logical bias are supplied by the caller.
The final add_plain is not a v1 executable instruction.
"""

from .validation import (DEFAULT_BUDGET, Invalid, Unsupported, Verdict, fields,
                         integer, layout, number, require, validate, vector)


def validate_affine(src, target, *, budget=DEFAULT_BUDGET, strategy="paths", stats=None):
    work = 0
    if stats is not None:
        stats.update(entries=0, hits=0, slice_hits=0, fallbacks=0)
    try:
        require(integer(budget), "invalid budget")
        if strategy not in ("paths", "memo"):
            raise Unsupported("unknown checking strategy")
        fields(src, "input", "weights", "output", "bias")
        fields(target, "version", "width", "ops", "outputs")
        require(integer(target["version"]) and target["version"] == 1, "invalid target version")
        ops, width = target["ops"], target["width"]
        require(integer(width, 1) and type(ops) is list and ops, "invalid affine circuit")
        last = len(ops)
        vector(target["outputs"], 1)
        require(integer(target["outputs"][0]) and target["outputs"][0] == last,
                "wrong public result")
        vector(ops[-1], 3)
        kind, reg, bias = ops[-1]
        require(kind == "add_plain" and integer(reg) and reg == last-1,
                "expected a final public addition")
        matrix = src["weights"]
        require(type(matrix) is list and matrix and type(matrix[0]) is list and matrix[0],
                "empty matrix")
        n, m = len(matrix[0]), len(matrix)
        charge = width*4+m*n+last
        if charge > budget:
            raise Unsupported("affine work budget exceeded")
        work = charge
        vector(bias, width)
        vector(src["bias"], m)
        require(all(map(number, src["bias"])), "invalid logical bias")
        layout(src["input"], 0, n, 1, width, public=True)
        layout(src["output"], 1, m, 1, width, public=True)
        for row in matrix:
            vector(row, n)
            require(all(number(x) and x in (0, 1) for x in row), "expected binary coefficients")
        for s, key in enumerate(src["output"]):
            wanted = 0 if key == "zero" else src["bias"][key]
            require(number(bias[s]) and bias[s] == wanted,
                    f"r{last}, slot {s}: expected bias {wanted}, got {bias[s]}")
        if reg == 0:
            # A permutation may be represented entirely by PACK. Do not
            # manufacture a rotate-by-zero or an identity multiplication.
            first = []
            for row in matrix:
                columns = [i for i, value in enumerate(row) if value]
                require(len(columns) <= 1, "PACK alone cannot add coordinates")
                first.append(columns[0] if columns else "zero")
            for s, key in enumerate(src["output"]):
                wanted = "zero" if key == "zero" else first[key]
                require(src["input"][s] == wanted, f"r0, slot {s}: wrong packed coordinate")
            return Verdict("ACCEPT", "packed projection and public bias verified", work)
        spec = dict(version=1, features=n, batch=1, input=src["input"],
                    nodes=[dict(op="linear", args=[0], weights=matrix)],
                    outputs=[dict(node=1, slots=src["output"])])
        prefix = dict(version=1, width=width, ops=ops[:-1], outputs=[reg])
        proof = dict(version=3, blocks=[dict(end=reg, slots=src["output"], rule="sum", tags=[])])
        v = validate(spec, prefix, proof, budget=budget-work, strategy=strategy, stats=stats)
        return Verdict(v.status, "linear prefix and public bias verified" if v.status == "ACCEPT"
                       else v.detail, work+v.work)
    except Invalid as e:
        return Verdict("REJECT", str(e), work)
    except Unsupported as e:
        return Verdict("UNKNOWN", str(e), work)
