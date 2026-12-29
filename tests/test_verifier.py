from fractions import Fraction
import unittest

import numpy as np

from benchmarks.verify import probes
from slotopt.compiler import Layout, compile_projections
from slotopt.ir import Builder
from slotopt.verify import verify


class TestVerifier(unittest.TestCase):
    def test_splits(self):
        for n in (2, 4, 8):
            w = np.arange(3*n*n).reshape(3, n, n) - 5
            for r in (1, 2, n):
                layout = Layout(n, 2, n*n*2, r)
                for b in range(1, n//r+1):
                    graph = compile_projections(w, layout, b)
                    self.assertIsNone(verify(graph, w, layout, chunk=3))

    def test_exact_arithmetic(self):
        b = Builder(2)
        k = 2**62
        y = b.mul(b.mul(0, [k, Fraction(1, 3)]), [k, 3])
        graph = b.finish(y)
        self.assertIsNone(verify(graph, [[[k*k, 0], [0, 1]]], Layout(2, 1, 2)))
        bad = verify(graph, [[[k*k+1, 0], [0, 1]]], Layout(2, 1, 2))
        self.assertEqual(bad.actual, k*k)
        self.assertEqual(bad.expected - bad.actual, 1)

    def test_domain(self):
        w = np.ones((1, 4, 4), dtype=int)
        layout = Layout(4, 1, 4)
        graph = compile_projections(w, layout)
        with self.assertRaises(TypeError):
            verify(graph, w.astype(float), layout)
        with self.assertRaises(TypeError):
            verify(compile_projections(w.astype(float), layout), w, layout)
        with self.assertRaises(ValueError):
            verify(graph, w, Layout(4, 2, 8))
        with self.assertRaises(ValueError):
            verify(graph, w, layout, budget=15)
        with self.assertRaises(ValueError):
            verify(graph, np.repeat(w, 2, axis=0), layout)

    def test_negative_controls(self):
        results = probes()
        for name, row in results.items():
            self.assertEqual(row["witness"] is None, name in ("blocked_masked", "interleaved"))
        failed = results["blocked_unmasked"]
        self.assertTrue(failed["ones_match"])
        self.assertEqual(failed["witness"]["feature"], 0)
        self.assertEqual(failed["witness"]["token"], 0)
        np.testing.assert_allclose(failed["encrypted_replay"]["actual_Q"],
                                   [1, 0, 0, 0, 0, 5, 9, 13], atol=1e-6)
