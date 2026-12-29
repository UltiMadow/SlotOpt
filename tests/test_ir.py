import unittest
from unittest.mock import patch

import numpy as np

from slotopt.ir import Builder
from slotopt.runtime import Plain, Prepared
from slotopt.ckks import Client


def dot():
    b = Builder(4)
    p = b.mul(b.x, [1, 2, 3, 4])
    half = b.add(p, b.rotate(p, 1))
    return b.finish(half, b.add(half, b.rotate(half, 2)))


class TestIR(unittest.TestCase):
    def test_dag(self):
        graph = dot()
        backend = Plain()
        with patch.object(backend, "mul", wraps=backend.mul) as mul:
            a, y = Prepared(graph, backend)([1, 2, 3, 4])
            self.assertEqual(mul.call_count, 1)
        np.testing.assert_array_equal(a, [5, 13, 25, 17])
        np.testing.assert_array_equal(y, [30]*4)
        self.assertEqual(graph.counts().offsets, (1, 2))
        self.assertEqual(graph.counts().peak_live, 3)
        self.assertEqual(graph.counts().depth, 1)

    def test_aliases(self):
        b = Builder(4)
        a = b.rotate(b.x, -1)
        y = b.add(a, a)
        p = b.finish(b.x, y, b.rotate(y, 8))
        out = Prepared(p, Plain())([1, 2, 3, 4])
        np.testing.assert_array_equal(out, [[1, 2, 3, 4], [8, 2, 4, 6], [8, 2, 4, 6]])
        self.assertEqual(p.counts().offsets, (3,))

    def test_invalid(self):
        for bad in [lambda b: b.add(0, 4), lambda b: b.mul(0, [1]),
                    lambda b: b.mul(0, [1, 2], mask=True), lambda b: b.rotate(0, .5)]:
            b = Builder(2)
            with self.assertRaises(ValueError):
                b.finish(bad(b))
        b = Builder(2)
        b.add(0, 0)
        with self.assertRaises(ValueError):
            b.finish(0)
        with self.assertRaises(ValueError):
            Prepared(dot(), Plain())([1])

    def test_encrypted_dot(self):
        client = Client(4)
        run = client.prepare(dot())
        for x in ([1, 2, 3, 4], [-1, 2, 0, 3], [0, 1, 0, 0]):
            expected = Prepared(dot(), Plain())(x)
            out = run(client.encrypt(x))
            np.testing.assert_allclose([client.decode(c) for c in out], expected, rtol=0, atol=1e-6)

    def test_encrypted_dense_matrix(self):
        n = 64
        rng = np.random.default_rng(78)
        w = rng.uniform(-1, 1, (n, n))
        b = Builder(n)
        y = None
        for k in range(n):
            v = b.mul(b.rotate(0, k), [row[(i+k) % n] for i, row in enumerate(w)])
            y = v if y is None else b.add(y, v)
        plan = b.finish(y)
        self.assertEqual(plan.counts().rotations, 63)
        client = Client(n)
        run = client.prepare(plan)
        x = rng.uniform(-1, 1, n)
        for v in (np.eye(n)[3], x, x):
            ct, = run(client.encrypt(v))
            np.testing.assert_allclose(client.decode(ct), w @ v, rtol=0, atol=1e-6)
