"""Isolated Rotom worker. Capture the reachable circuit, including through CS."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
from math import prod
import os
import random
import sys

import numpy as np

from slotopt.ir import Builder, Program
from slotopt.runtime import Plain, Prepared
from benchmarks.polynomials import target_maps
from .design import ROOT, WHEEL, CONFIG, canonical, digest, polynomial_digest, samples
from .sources import build, expected


class Unsupported(Exception):
    pass


def ids(placed, count):
    values = np.asarray(placed).ravel()
    if not np.all(np.isfinite(values)) or not np.all(values == np.floor(values)):
        raise Unsupported("nonintegral mapping")
    if set(map(int, values)) - {0} != set(range(1, count+1)):
        raise Unsupported("incomplete packed interface")
    return ["zero" if j == 0 else int(j)-1 for j in values]


def inventory(root):
    from backends.toy import _toy_post_order
    return dict(Counter(t.op.name for t in _toy_post_order(root)))


def serial(graph):
    ops = []
    for op in graph.ops:
        extra = [op.shift] if op.kind == "rotate" else [list(op.weights)] if op.weights else []
        ops.append([op.kind, *op.args, *extra])
    return dict(version=1, width=graph.width, ops=ops, outputs=list(graph.outputs))


def translate(root, env, toy, args, inputs):
    """Evaluate public subexpressions, preserve DAG sharing and every nontrivial mask."""
    from backends.toy import Toy, _toy_post_order
    from ir.he import HEOp
    from frontends.tensor import TensorOp

    width = args.n
    tags = defaultdict(list)
    for kernel, cts in env.items():
        for term in cts.values():
            if hasattr(term, "op"):
                tags[term].append(kernel.op.name)
    lower = Builder(width)
    mapped, origins = {}, defaultdict(list)
    pack_map = None
    first_key = next(iter(inputs))
    x = inputs[first_key]
    numbered = dict(inputs, **{first_key: np.arange(1, x.size+1).reshape(x.shape)})
    numbering = Toy({}, numbered, args)
    for t in _toy_post_order(root):
        toy.env[t] = toy.eval(t)
        kind = t.op
        a = t.cs[0] if t.cs else None
        if kind == HEOp.PACK:
            if not a.secret:
                continue
            if a.term.op != TensorOp.TENSOR or a.term.cs[0] != first_key or a.num_ct() != 1:
                raise Unsupported("nontrivial secret pack or multiple ciphertexts")
            mapping = ids(numbering.eval_pack(t), x.size)
            if len(mapping) != width or (pack_map is not None and pack_map != mapping):
                raise Unsupported("multiple input encodings")
            pack_map = mapping
            reg = 0
        elif kind in (HEOp.ZERO_MASK, HEOp.MASK, HEOp.CONST, HEOp.INDICES):
            continue
        elif kind in (HEOp.ROT, HEOp.CS):
            if a not in mapped:
                continue
            reg = lower.rotate(mapped[a], int(t.cs[1])) if kind == HEOp.ROT else mapped[a]
        elif kind in (HEOp.ADD, HEOp.MUL):
            b = t.cs[1]
            if a not in mapped and b not in mapped:
                continue
            if a in mapped and b in mapped:
                if kind == HEOp.ADD:
                    reg = lower.add(mapped[a], mapped[b])
                elif mapped[a] == mapped[b]:
                    reg = lower.square(mapped[a])
                else:
                    raise Unsupported("ciphertext product other than square")
            elif kind == HEOp.MUL:
                data, pt = (a, b) if a in mapped else (b, a)
                v = np.asarray(toy.env[pt]).ravel()
                if len(v) != width or not np.all(np.isfinite(v)) or not np.all(v == np.floor(v)):
                    raise Unsupported("unsupported plaintext vector")
                reg = lower.mul(mapped[data], list(map(int, v)), mask=pt.op == HEOp.MASK)
            else:
                raise Unsupported("plaintext addition")
        else:
            raise Unsupported("unsupported "+kind.name)
        mapped[t] = reg
        if t in tags:
            origins[reg].extend(tags[t])
    if root not in mapped or pack_map is None:
        raise Unsupported("no single secret result")
    graph = lower.finish(mapped[root])
    return graph, pack_map, dict(origins)


def collect(row, rolls, record):
    from assignment.assignment import LayoutAssignment
    from lower.lower import Lower
    from backends.toy import Toy
    from tests.test_util import get_default_args
    from util.layout_util import apply_layout

    np.random.seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    term, inputs, width, ref = build(row, record["form"])
    args = get_default_args()
    args.backend, args.n, args.rolls = "toy", width, rolls
    args.skip_toy_eval_checks = True
    shapes = [list(v.shape) for v in inputs.values()]
    record.update(width=width, shapes=shapes, source=digest([row, shapes,
                  [v.tolist() for v in list(inputs.values())[1:]], CONFIG["rotom"]]))
    kernel = LayoutAssignment(term, args).run()
    record["output_layout"] = kernel.layout.layout_str()
    lower = Lower(kernel)
    lower.lower()
    record["kernels"] = [[k.op.name, k.layout.layout_str(), len(v)] for k,v in lower.env.items()]
    if len(lower.env[kernel]) != 1:
        raise Unsupported("multiple output ciphertexts")
    record["before"] = inventory(lower.env[kernel][0])
    lower.opt()
    root = lower.env[kernel][0]
    record["after"] = inventory(root)
    if any(len(v)>1 and k.layout.secret for k,v in lower.env.items()):
        raise Unsupported("multiple secret ciphertexts")
    toy = Toy(lower.env, inputs, args)
    graph, packed, origins = translate(root, lower.env, toy, args, inputs)
    target = serial(graph)
    record["target"] = digest(target)
    dense = np.asarray(term.eval(inputs))
    from ir.dim import DimType
    dims = kernel.layout.get_dims()
    if dense.size == 1 and dims and all(d.dim_type == DimType.EMPTY for d in dims):
        # Rotom apply_layout assumes at least one indexed dimension.
        # Check the explicit all-gap scalar convention against every Toy slot.
        output = [0]+["zero"]*(width-1)
        record["scalar_map"] = "first slot plus zeros"
    else:
        output = ids(apply_layout(np.arange(1, dense.size+1).reshape(dense.shape),kernel.layout),dense.size)
    record["interface"] = digest([packed,output])
    physical = [0 if j=="zero" else dense.ravel()[j] for j in output]
    if len(output) != width or not np.array_equal(physical, np.asarray(toy.env[root]).ravel()):
        raise Unsupported("Toy and dense output disagree")
    x = next(iter(inputs.values())).ravel()
    encoded = [0 if j == "zero" else x[j] for j in packed]
    if not np.array_equal(Prepared(graph, Plain())(encoded)[0], physical):
        raise Unsupported("SlotOpt physical replay disagrees with Toy")
    record["toy"] = "matches dense and physical replay"
    record["counts"] = vars(graph.counts())
    if width > CONFIG["max_exact_width"] or len(graph.ops)>CONFIG["max_ops"]:
        # A concrete counterexample can disprove erasure even above the exact budget.
        if graph.ops[-1].kind == "mask" and graph.outputs == (len(graph.ops),):
            before = Program(width, graph.ops[:-1], graph.ops[-1].args)
            raw, = Prepared(before, Plain())(encoded)
            changes = np.flatnonzero(raw != physical)
            if len(changes):
                j = int(changes[0])
                record["public_mask_counterexample"] = dict(slot=j, want=float(physical[j]),
                                                            got=float(raw[j]), changes=len(changes))
        record["status"] = "STRUCTURAL"
        return
    if ref is None:
        raise Unsupported("no independent specification")
    src = dict(features=prod(shapes[0]),batch=1,input=packed)
    want = expected(ref,inputs,output)
    if target_maps(src,target) != want:
        raise Unsupported("import and exact logical output disagree")
    record.update(status="EXACT", logical=polynomial_digest(want),
                  fixture=dict(src=src,target=target,origins=origins,output=output))


def run(row, rolls, form="original"):
    if row["split"] != "dev":
        raise ValueError("holdout")
    record = dict(id=row["id"], rolls=rolls, form=form)
    try:
        collect(row, rolls, record)
    except Unsupported as exc:
        record.update(status="UNSUPPORTED", reason=str(exc))
    except Exception as exc:
        import traceback
        tb = traceback.extract_tb(exc.__traceback__)[-1]
        record.update(status="ERROR",reason=f"{type(exc).__name__} {os.path.basename(tb.filename)}:{tb.lineno} {str(exc)[:120]}")
        if os.environ.get("SURVEY_TRACE"):
            traceback.print_exc()
    return record


if __name__ == "__main__":
    import resource
    cap = CONFIG["worker_mib"] * 1024**2
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    sys.path[:0] = [str(ROOT.resolve()), str(WHEEL.resolve())]
    import io
    selected = next(s for s in samples() if s["id"] == sys.argv[1])
    with redirect_stdout(io.StringIO()), redirect_stderr(sys.stderr if os.environ.get("SURVEY_TRACE") else io.StringIO()):
        data = [run(selected,r) for r in CONFIG["layouts"]]
        if selected["group"] == "grid" and selected["template"] in (
            "slice","split_add","square_slice","residual_slice"):
            data += [run(selected,r,"split-index") for r in CONFIG["layouts"]]
            if selected["n"]//selected["g"] == 2:
                data += [run(selected,r,"integer-index") for r in CONFIG["layouts"]]
    print(canonical(data))
