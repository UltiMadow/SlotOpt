import unittest

import numpy as np

from slotopt.ckks import Client
from slotopt.compiler import Layout, compile_projections, row_dots
from slotopt.runtime import Plain, Prepared


class TestCompiler(unittest.TestCase):
    def test_exact_small_sweep(self):
        rng = np.random.default_rng(7)
        for n in (1, 2, 4, 8, 16):
            w = rng.integers(-5, 6, (3, n, n))
            for batch in (1, 2, 4):
                x = rng.integers(-10, 11, (n, batch))
                for bit in range(n.bit_length()):
                    r = 1 << bit
                    layout = Layout(n, batch, 2*n*r*batch, r)
                    for b in range(1, n//r+1):
                        for share in (False, True):
                            p = compile_projections(w, layout, b, share=share)
                            actual = Prepared(p, Plain())(layout.pack(x))
                            np.testing.assert_array_equal(actual, layout.expected(w @ x))
                            c = p.counts()
                            self.assertEqual(c.products, 3*n//r)
                            self.assertEqual(c.rotations, (b-1)*(1 if share else 3)
                                             + 3*((n//r-1)//b + bit))

    def test_row_dot_contract(self):
        rng = np.random.default_rng(12)
        layout = Layout(4, 2, 16)
        w, x = rng.normal(size=(3, 4, 4)), rng.normal(size=(4, 2))
        result = Prepared(row_dots(w, layout), Plain())(layout.pack(x))
        expected = np.tile((w @ x).reshape(12, 2), (1, 8))
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_all_four_basis_vectors(self):
        w = np.arange(48).reshape(3, 4, 4) - 10
        for share in (False, True):
            p = compile_projections(w, Layout(4, 1, 4), 2, share=share)
            run = Prepared(p, Plain())
            for j, x in enumerate(np.eye(4)):
                np.testing.assert_array_equal(run(x), w[:, :, j])
            c = p.counts()
            self.assertEqual((c.rotations, c.offsets, c.products, c.additions),
                             (4 if share else 6, (1, 2), 12, 9))

    def test_invalid_parameters(self):
        for shape in ((8, 2, 8), (8, 2, 32, 3), (8, 2, 32, 4)):
            with self.assertRaises(ValueError):
                Layout(*shape)
        with self.assertRaises(ValueError):
            compile_projections(np.ones((1, 4, 4)), Layout(4, 1, 8, 2), 3)
        with self.assertRaises(ValueError):
            compile_projections(np.ones((4, 4)), Layout(4, 1, 4))

    def test_ckks_hybrid(self):
        rng = np.random.default_rng(5)
        n, batch, slots = 8, 2, 128
        client = Client(slots)
        w, x = rng.normal(size=(3, n, n)), rng.normal(size=(n, batch))
        for r, b, share in [(1, 8, False), (1, 3, True), (2, 3, True), (8, 1, True)]:
            layout = Layout(n, batch, slots, r)
            run = client.prepare(compile_projections(w, layout, b, share=share))
            out = run(client.encrypt(layout.pack(x)))
            np.testing.assert_allclose([client.decode(y) for y in out],
                                       layout.expected(w @ x), rtol=0, atol=1e-6)
