"""Export small, reproducible v1 validation problems from the actual linear emitters."""

import argparse
from pathlib import Path

import numpy as np

from examples.ffn_layout_probe import down, load_ffn
from slotopt.compiler import Layout, compile_projections
from slotopt.lowering import Export, labels, split_down, write_case
from slotopt.stacked import compile_stacked_packed


def single(w, batch, baby):
    n = len(w)
    shape = Layout(n, batch, 2*n*batch)
    slots = list(range(n*batch))*2
    source = dict(version=1, features=n, batch=batch, input=slots,
                  nodes=[dict(op="linear", args=[0], weights=w.tolist())],
                  outputs=[dict(node=1, slots=slots.copy())])
    export = Export(shape.slots)
    export.linear(0, w, lambda a: compile_projections([a], shape, baby), slots)
    return export.finish(source)


def ffn(w, u, batch, baby, *, residual=False, fork=False, omit_carry=False, split=False):
    """W and U are the trusted, unpadded mathematical matrices.

    The final three-block tile is unspecified at both internal boundaries.
    The rectangular kernel pads its *own* columns with structural zeros.
    """
    h, n = w.shape
    if h not in (3*n, 4*n) or u.shape != (n, h):
        raise ValueError("expected n -> 3n or 4n -> n")
    shape = Layout(n, batch, 4*n*batch)
    periodic = list(range(n*batch))*4
    hidden = list(range(h*batch)) + ["any"]*((4*n-h)*batch)
    nodes = [dict(op="linear", args=[0], weights=w.tolist()),
             dict(op="square", args=[1]), dict(op="linear", args=[2], weights=u.tolist())]
    if residual:
        nodes.append(dict(op="add", args=[0, 3]))
    outputs = [dict(node=len(nodes), slots=periodic.copy())]
    if fork:
        nodes.append(dict(op="square", args=[3]))
        outputs.append(dict(node=len(nodes), slots=periodic.copy()))
    source = dict(version=1, features=n, batch=batch, input=periodic, nodes=nodes, outputs=outputs)
    export = Export(shape.slots)
    export.linear(0, w, lambda a: compile_stacked_packed(a.reshape(-1, n, n), shape, baby), hidden)
    export.pointwise("square", [1], hidden)
    if split:
        if omit_carry:
            raise ValueError("carry mutation applies to the packed kernel only")
        export.linear(2, u, lambda a: split_down(a, shape, baby), periodic)
    else:
        export.linear(2, u, lambda a: down(np.pad(a, ((0, 0), (0, 4*n-h))), batch, baby,
                                           omit_carry=omit_carry), periodic)
    if residual:
        export.pointwise("add", [0, 3], periodic)
    if fork:
        export.pointwise("square", [3], periodic)
    return export.finish(source)


def fixture(n=3, blocks=3, batch=2, baby=2, **options):
    w = np.arange(1, blocks*n*n+1).reshape(-1, n)
    return ffn(w, -w.T, batch, baby, **options)


def bert_case(path):
    return ffn(*load_ffn(path), 8, 11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--omit-carry", action="store_true")
    group.add_argument("--model", type=Path, help="export the pinned BERT FFN instead")
    args = parser.parse_args()
    case = (bert_case(args.model) if args.model else
            fixture(residual=True, fork=True, omit_carry=args.omit_carry))
    write_case(args.directory, case)


if __name__ == "__main__":
    main()
