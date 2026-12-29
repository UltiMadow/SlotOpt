import unittest

import numpy as np

from benchmarks.gather import plans
from slotopt.ckks import Client
from slotopt.compiler import Layout
from slotopt.schedule import Case, candidates, choose, compile_case, estimate
from slotopt.verify import verify


class TestGroupedGather(unittest.TestCase):
    def test_exact_and_counts(self):
        rng = np.random.default_rng(58)
        for n, batch, r in [(4, 1, 2), (8, 2, 8), (16, 2, 4), (6, 2, 2)]:
            slots = 2*n*batch*r
            w = rng.integers(-7, 8, (3, n, n))
            for g in (0, 1, 2, 3, n):
                p = Case(r, min(3, n//r), fixed=True, gather_width=g)
                graph = compile_case(w, Layout(n, batch, slots, r), p)
                self.assertIsNone(verify(graph, w, Layout(n, batch, slots)))
                st, obs = estimate(n, batch, slots, p), graph.counts()
                self.assertEqual(st.gather_rotations, g-1+(n-1)//g if g else n-1)
                self.assertEqual((st.rotations, st.offsets, st.products, st.additions+n-1),
                                 (obs.rotations, obs.offsets, obs.products, obs.additions))
                self.assertEqual((obs.depth, obs.masks), (2, n))

    def test_cost_and_search(self):
        p = plans("bert")[-1]
        d = estimate(128, 8, 4096, p)
        self.assertEqual((d.gather_rotations, d.gather_outer, d.rotations), (21, 11, 43))
        costs = dict(rot0=4, rot1=3, rot2=2, mul0=1, mul1=1, add1=.1, add2=.05)
        self.assertAlmostEqual(d.score(costs) - d.score(costs, "ignore_conversion"),
                               10*4 + 11*3 + 128 + 127*.1 + d.early*(3-4) + d.late*(2-3)
                               + d.additions*(.05-.1))
        cases = list(candidates(64, 1, 4096, fixed=True, gather_width=8))
        stats = {c: estimate(64, 1, 4096, c) for c in cases}
        self.assertEqual(len(cases), 190)
        self.assertEqual(choose(cases, stats, costs).gather_width, 8)
        self.assertEqual(choose(cases, stats, costs, max_depth=1).r, 1)

    def test_bad_width(self):
        for g in (-1, 5, 2.5, True):
            with self.assertRaises(ValueError):
                list(candidates(4, 1, 16, fixed=True, gather_width=g))
            with self.assertRaises(ValueError):
                estimate(4, 1, 16, Case(2, 1, fixed=True, gather_width=g))
        with self.assertRaises(ValueError):
            Case(2, 1, gather_width=2)
        with self.assertRaises(ValueError):
            Case(1, 1, fixed=True, gather_width=2)

    def test_encrypted_tail_group(self):
        rng = np.random.default_rng(53)
        w = rng.normal(size=(3, 8, 8))
        x = rng.normal(size=(8, 2))
        source = Layout(8, 2, 128)
        p = Case(4, 2, fixed=True, gather_width=3)
        graph = compile_case(w, Layout(8, 2, 128, 4), p)
        client = Client(128, depth=2)
        result = client.prepare(graph)(client.encrypt(source.pack(x)))
        np.testing.assert_allclose([client.decode(y) for y in result],
                                   source.expected(w @ x), rtol=0, atol=1e-6)
