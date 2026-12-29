import unittest
import weakref

import numpy as np

from slotopt.ckks import Client
from slotopt.compiler import Layout
from slotopt.ir import Builder
from slotopt.runtime import Plain, Prepared
from slotopt.schedule import Case, compile_case


class Spy(Plain):
    def __init__(self):
        self.handles = []
        self.calls = []

    def precompute(self, x):
        value = x.copy()
        self.handles.append(weakref.ref(value))
        return value

    def fast_rotate(self, x, k, digits):
        if not np.array_equal(x, digits):
            raise AssertionError("wrong source")
        self.calls.append((k, sum(h() is not None for h in self.handles)))
        return np.roll(x, -k)


class TestHoist(unittest.TestCase):
    def test_source_lifetime(self):
        b = Builder(8)
        y = b.mul(b.x, range(8))
        z = b.add(y, b.x)
        graph = b.finish(b.rotate(b.x, 2), b.rotate(y, 3), b.rotate(b.x, -1),
                         b.rotate(y, 5), b.rotate(z, 1), b.add(y, b.x))
        spy = Spy()
        run = Prepared(graph, spy)
        self.assertEqual(run.fast_rotations, 4)
        for shift in (0, 20):
            x = np.arange(8) + shift
            np.testing.assert_equal(run(x, hoist=True), run(x))
            self.assertTrue(all(h() is None for h in spy.handles))
        self.assertEqual(spy.calls, [(2, 1), (3, 2), (7, 2), (5, 1)] * 2)
        self.assertEqual(len(spy.handles), 4)
        with self.assertRaises(ValueError):
            Prepared(graph, Plain())(x, hoist=True)

    def test_encrypted_programs(self):
        client = Client(256, depth=2)
        rng = np.random.default_rng(222)
        source = Layout(16, 2, 256)
        w = rng.normal(size=(3, 16, 16))
        for case in (Case(1, 6), Case(4, 4, fixed=True),
                     Case(4, 4, fixed=True, gather_width=5)):
            graph = compile_case(w, Layout(16, 2, 256, case.r), case)
            run = client.prepare(graph)
            self.assertEqual(len(run.last_rotation), 1 + int(case.fixed))
            for _ in range(2):
                x = rng.normal(size=(16, 2))
                ct = client.encrypt(source.pack(x))
                regular, fast = run(ct), run(ct, hoist=True)
                for outputs in (regular, fast):
                    self.assertEqual({y.GetLevel() for y in outputs}, {1 + int(case.fixed)})
                    np.testing.assert_allclose([client.decode(v) for v in outputs],
                                               source.expected(w @ x), rtol=0, atol=1e-6)
