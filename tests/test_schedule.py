import unittest

import numpy as np

from benchmarks.search import design
from slotopt.ckks import Client
from slotopt.compiler import Layout
from slotopt.schedule import Case, candidates, choose, compile_case, estimate
from slotopt.verify import verify


class TestScheduling(unittest.TestCase):
    def test_rank_before_timing(self):
        costs = dict(rot0=3, rot1=2, rot2=1, mul0=1, mul1=2, add1=.1, add2=.05)
        for n, batch in [(16, 1), (64, 1), (64, 16), (64, 64)]:
            space, measured, picks = design(n, batch, 4096, costs, full=n == 16)
            for policy in ("free", "fixed"):
                self.assertTrue(set(picks[policy].values()) <= measured[policy])
                self.assertTrue(measured[policy] <= set(space[policy]))
                if n == 16:
                    self.assertEqual(measured[policy], set(space[policy]))
                if batch == 64:
                    self.assertTrue(all(p.r == 1 for p in space[policy]))
            self.assertEqual(picks["free"]["full"].r, picks["fixed"]["ignore_conversion"].r)
            self.assertEqual(picks["free"]["full"].b, picks["fixed"]["ignore_conversion"].b)

    def test_one_mask_layer(self):
        free = estimate(64, 1, 4096, Case(64, 1))
        fixed = estimate(64, 1, 4096, Case(64, 1, fixed=True))
        self.assertEqual(free.rotations, 18)
        self.assertEqual((fixed.rotations, fixed.masks), (81, 64))
        self.assertEqual(fixed.depth, 2)
        self.assertEqual(fixed.products, free.products)
        unit = dict.fromkeys(("rot0", "rot1", "rot2", "mul0", "mul1", "add1", "add2"), 1)
        self.assertEqual(fixed.score(unit) - free.score(unit), 63 + 64 + 63)
        self.assertEqual(fixed.score(unit, "ignore_conversion"), free.score(unit))

    def test_estimates_and_exact_translation(self):
        rng = np.random.default_rng(39)
        for n in (2, 4, 8):
            batch, slots = 2, 2*n*n
            w = rng.integers(-10, 11, (3, n, n))
            for fixed in (False, True):
                for plan in candidates(n, batch, slots, fixed=fixed):
                    layout = Layout(n, batch, slots, plan.r)
                    graph = compile_case(w, layout, plan)
                    boundary = Layout(n, batch, slots) if fixed else layout
                    self.assertIsNone(verify(graph, w, boundary))
                    counts = graph.counts()
                    stats = estimate(n, batch, slots, plan)
                    self.assertEqual(counts.offsets, stats.offsets)
                    self.assertEqual(counts.rotations, stats.rotations)
                    self.assertEqual(counts.masks, stats.masks)
                    self.assertEqual(counts.products, stats.products)
                    self.assertEqual(counts.depth, stats.depth)
                    self.assertEqual(counts.additions, stats.additions + max(0, stats.masks-1))

    def test_limits(self):
        plans = list(candidates(64, 1, 4096, fixed=True))
        self.assertEqual(len(plans), 127)
        stats = {p: estimate(64, 1, 4096, p) for p in plans}
        self.assertEqual(choose(plans, stats, {}, max_offsets=14, model="rotations"), Case(1, 8))
        self.assertEqual(choose(plans, stats, {}, max_depth=1, model="rotations"), Case(1, 13))
        with self.assertRaises(ValueError):
            choose(plans, stats, {}, max_offsets=0, model="rotations")
        self.assertEqual(len(list(candidates(64, 64, 4096))), 64)
        self.assertEqual(estimate(64, 1, 4096, Case(1, 8, False)).rotations, 42)

    def test_fixed_input_real(self):
        client = Client(128, depth=2)
        rng = np.random.default_rng(7)
        w, x = rng.normal(size=(3, 8, 8)), rng.normal(size=(8, 2))
        source = Layout(8, 2, 128)
        ct = client.encrypt(source.pack(x))
        for r, b in [(1, 3), (2, 3), (4, 2), (8, 1)]:
            graph = compile_case(w, Layout(8, 2, 128, r), Case(r, b, fixed=True))
            result = client.prepare(graph)(ct)
            np.testing.assert_allclose([client.decode(v) for v in result],
                                       source.expected(w @ x), rtol=0, atol=1e-6)
