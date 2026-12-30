"""Feasibility probe for a packed linear-square-linear boundary. No performance claims.

Run from the repository root with python -m examples.ffn_layout_probe.
Pass --ckks for a small encrypted example and --model PATH to also use the
published BERT matrices. The input and activation are deliberately synthetic.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from slotopt.compiler import Layout
from slotopt.contracts import ANY, Contract, stacked
from slotopt.demand import Consumer, check_boundary, input_demand
from slotopt.ir import Builder
from slotopt.runtime import Prepared
from slotopt.stacked import compile_stacked_packed
from slotopt.verify import Symbolic


def up(w, batch, b):
    """Return the packed height-4n linear result as a single ciphertext."""
    n = w.shape[1]
    if w.shape != (4*n, n):
        raise ValueError("expected [4n,n]")
    layout = Layout(n, batch, 4*n*batch)
    return compile_stacked_packed(w.reshape(4, n, n), layout, b)


def down(u, batch, b, *, omit_carry=False):
    """Map four different input tiles to four copies of the same output."""
    n = u.shape[0]
    if u.shape != (n, 4*n) or not 1 <= b <= n:
        raise ValueError("expected [n,4n] and a valid baby width")
    dag = Builder(4*n*batch)
    j = np.arange(dag.width) // batch
    babies = [dag.rotate(dag.x, i*batch) for i in range(b)]
    out = None
    for s in range(0, n, b):
        subtotal = None
        for k in range(s, min(n, s+b)):
            # A physical rotation crosses the tile boundary for j % n + k >= n.
            col = (j+k) % (4*n)
            if omit_carry:
                col = (j//n)*n + (j+k) % n
            d = u[j % n, col]
            term = dag.mul(babies[k-s], np.roll(d, s*batch))
            subtotal = term if subtotal is None else dag.add(subtotal, term)
        group = dag.rotate(subtotal, s*batch)
        out = group if out is None else dag.add(out, group)
    for offset in (n*batch, 2*n*batch):
        out = dag.add(out, dag.rotate(out, offset))
    return dag.finish(out)


def check_spare_tile():
    """Only three of four tiles are meaningful. A faulty shift can read padding."""
    u = np.ones((2, 8), dtype=int)
    u[:, 6:] = 0
    correct = down(u, 1, 2)
    broken = down(u, 1, 2, omit_carry=True)
    h = np.eye(8, dtype=object)
    transfer = Prepared(correct, Symbolic())(h)[0]
    faulty = Prepared(broken, Symbolic())(h)[0]
    np.testing.assert_array_equal(transfer, np.tile(u, (4, 1)))
    for graph, matrix in ((correct, transfer), (broken, faulty)):
        # Nonnegative coefficients in this example rule out cancellation.
        support = set(np.flatnonzero(np.any(matrix != 0, axis=0)))
        if input_demand(graph) != support:
            raise AssertionError("dependencies disagree with exact matrix")
    if input_demand(correct) != set(range(6)) or faulty[1, 6] != 1:
        raise AssertionError("missing spare-slot witness")
    nominal = stacked("h", Layout(2, 1, 8))
    spare = Contract(nominal.slots[:6] + (ANY, ANY))
    main = Consumer("down", correct, nominal)
    print("spare tile: live slots", sorted(check_boundary(spare, main)))
    residual = Builder(8)
    skip = residual.finish(residual.rotate(0, 1))
    for other in (Consumer("omitted carry", broken, nominal), Consumer("skip", skip, nominal)):
        try:
            check_boundary(spare, main, other)
        except ValueError as error:
            print("expected rejection:", error)
        else:
            raise AssertionError(f"lost a read by {other.name}")


def check_small():
    """Compare the two linear maps to independently built Kronecker matrices."""
    checked = 0
    for n in (2, 3, 4, 8):
        w = np.arange(1, 4*n*n+1).reshape(4*n, n)
        u = np.arange(-4*n*n, 0).reshape(n, 4*n)
        for batch in (1, 2):
            eye = np.eye(batch, dtype=object)
            x = np.tile(np.eye(n*batch, dtype=object), (4, 1))
            h = np.eye(4*n*batch, dtype=object)
            for b in range(1, n+1):
                top, bottom = up(w, batch, b), down(u, batch, b)
                np.testing.assert_array_equal(Prepared(top, Symbolic())(x)[0], np.kron(w, eye))
                np.testing.assert_array_equal(Prepared(bottom, Symbolic())(h)[0],
                                              np.tile(np.kron(u, eye), (4, 1)))
                checked += 2
    print(f"{checked} exact linear-map checks passed")

    # One nonzero path is enough to distinguish the wrong block index.
    w = np.zeros((8, 2), dtype=int)
    u = np.zeros((2, 8), dtype=int)
    w[0, 0] = u[1, 0] = 1
    x = np.tile(np.array([[1], [0]], dtype=object), (4, 1))
    h = Prepared(up(w, 1, 2), Symbolic())(x)[0] ** 2
    good = Prepared(down(u, 1, 2), Symbolic())(h)[0]
    bad = Prepared(down(u, 1, 2, omit_carry=True), Symbolic())(h)[0]
    np.testing.assert_array_equal(good, np.tile([[0], [1]], (4, 1)))
    np.testing.assert_array_equal(bad, np.zeros_like(good))
    print(f"n=2, output slot 1: reference={good[1,0]}, omitted carry={bad[1,0]}")


def encrypted(w, u, batch, b):
    from slotopt.ckks import Client
    n = w.shape[1]
    x = np.random.default_rng(741).uniform(-0.1, 0.1, (n, batch))
    layout = Layout(n, batch, 4*n*batch)
    client = Client(layout.slots, depth=3)
    client.cc.EvalMultKeyGen(client.keys.secretKey)
    first = client.prepare(up(w, batch, b))
    last = client.prepare(down(u, batch, b))
    ct = client.encrypt(layout.pack(x))
    h, = first(ct, hoist=True)
    squared = client.cc.EvalMult(h, h)
    y, = last(squared, hoist=True)
    ref = np.tile((u @ ((w @ x)**2)).ravel(), 4)
    decoded = client.decode(y)
    np.testing.assert_allclose(decoded, ref, atol=1e-6, rtol=0)
    error = np.max(np.abs(decoded-ref))
    levels = [t.GetLevel() for t in (ct, h, squared, y)]
    print(f"n={n}, B={batch}, b={b}, slots={layout.slots}, levels={levels}, max_abs={error:.3g}")


def load_ffn(path):
    """The two unpadded first-layer FFN matrices of the pinned checkpoint."""
    from benchmarks.bert import DIGEST
    from safetensors import safe_open
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected BERT checkpoint digest")
    with safe_open(str(path), framework="np") as f:
        w = f.get_tensor("bert.encoder.layer.0.intermediate.dense.weight").astype(float)
        u = f.get_tensor("bert.encoder.layer.0.output.dense.weight").astype(float)
    return w, u


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckks", action="store_true", help="run a small OpenFHE example")
    parser.add_argument("--model", type=Path, help="run a second OpenFHE example on pinned FFN weights")
    args = parser.parse_args()
    check_small()
    check_spare_tile()
    if args.ckks or args.model:
        rng = np.random.default_rng(419)
        encrypted(rng.uniform(-1, 1, (32, 8)), rng.uniform(-1, 1, (8, 32)), 2, 3)
    if args.model:
        encrypted(*load_ffn(args.model), 8, 11)


if __name__ == "__main__":
    main()
