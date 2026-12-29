import unittest

import numpy as np

from slotopt.ckks import Client
from slotopt.compiler import Layout
from slotopt.ir import Builder
from slotopt.schedule import Case, candidates, compile_case, estimate, replicate_input
from slotopt.verify import verify


class TestShiftedTiles(unittest.TestCase):
    def test_maps_and_counts(self):
        rng = np.random.default_rng(144)
        for n, batch, r in [(4, 1, 2), (6, 3, 2), (8, 2, 4), (8, 1, 8), (16, 2, 4)]:
            slots = 2*n*batch*r
            w = rng.integers(-10, 11, size=(3, n, n))
            for g in {0, 1, min(3, r), r}:
                for b in {1, min(3, n//r), n//r}:
                    case = Case(r, b, fixed=True, gather_width=g, shifted=True)
                    graph = compile_case(w, Layout(n, batch, slots, r), case)
                    self.assertIsNone(verify(graph, w, Layout(n, batch, slots)))
                    st, obs = estimate(n, batch, slots, case), graph.counts()
                    self.assertEqual((st.rotations, st.offsets, st.products, st.additions+r-1, r, 2),
                                     (obs.rotations, obs.offsets, obs.products, obs.additions,
                                      obs.masks, obs.depth))

    def test_missing_carry(self):
        # If the input rotation crosses into the next tile, using the old tile's
        # label gives the wrong weight. Construct that invalid program directly.
        w = np.arange(16).reshape(1, 4, 4)
        b = Builder(8)
        x = replicate_input(b, Layout(4, 1, 8, 2), shifted=True)
        j = np.arange(8)
        terms = [b.mul(b.rotate(x, k), w[0, j%4, (j+k+2*(j//4))%4]) for k in (0, 1)]
        y = b.add(*terms)
        graph = b.finish(b.add(y, b.rotate(y, 4)))
        self.assertIsNotNone(verify(graph, w, Layout(4, 1, 8)))

    def test_scheduling_and_limits(self):
        plans = list(candidates(8, 1, 64, fixed=True, shifted=True))
        self.assertEqual(len(set(plans)), len(plans))
        self.assertIn(Case(4, 2, fixed=True, gather_width=2, shifted=True), plans)
        with self.assertRaises(ValueError):
            estimate(8, 1, 64, Case(4, 1, fixed=True, gather_width=5, shifted=True))
        with self.assertRaises(ValueError):
            list(candidates(8, 1, 64, shifted=True))

    def test_ckks(self):
        client = Client(256, depth=2)
        source = Layout(16, 2, 256)
        rng = np.random.default_rng(947)
        w = rng.normal(size=(3, 16, 16))
        for g in (0, 2, 3):
            case = Case(4, 3, fixed=True, gather_width=g, shifted=True)
            run = client.prepare(compile_case(w, Layout(16, 2, 256, 4), case))
            for _ in range(2):
                x = rng.normal(size=(16, 2))
                ys = run(client.encrypt(source.pack(x)), hoist=True)
                np.testing.assert_allclose([client.decode(y) for y in ys], source.expected(w @ x),
                                           rtol=0, atol=1e-6)
