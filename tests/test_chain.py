"""DP optimality, resource constraints and end-to-end layout lowering."""

from dataclasses import replace
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.polynomials import difference
from slotopt.chain import Chain, source_for
from slotopt.chain_search import ChainSearch, Edge, Infeasible


def profile(slots=16, depth=4):
    names = ("rotate", "fast", "prep", "add", "square", "mul")
    return dict(slots=slots, depth=depth, scales=list(range(1, depth+2)),
                mode="FLEXIBLEAUTOEXT", unit="ns",
                prices=[dict.fromkeys(names, 1) for _ in range(depth+1)])


def edge(src, dst, price, keys=(), depth=1):
    return Edge(src, dst, "test", src, 0, depth, frozenset(keys), ((0, "mul", price),))


class SearchTests(unittest.TestCase):
    def test_conversion_counterexample(self):
        search = ChainSearch([[edge("P", "A", 5), edge("P", "B", 7)],
                              [edge("A", "P", 6+4), edge("B", "P", 4)]],
                             profile(), start="P", end="P")
        self.assertEqual(search.solve(policy="greedy").score, 15)
        self.assertEqual(search.solve().score, 11)
        self.assertEqual(search.solve(), search.exhaustive())

    def test_key_identity_matters_even_when_counts_are_equal(self):
        stages = [[edge("P", "A", 3, [1]), edge("P", "A", 7, [2])],
                  [edge("A", "P", 1, [2])]]
        uncapped = ChainSearch(stages, profile(), start="P", end="P")
        self.assertEqual(uncapped.solve().score, 4)
        search = ChainSearch(stages, profile(), key_cap=1, start="P", end="P")
        self.assertEqual(search.solve(), search.exhaustive())
        self.assertEqual(search.solve().offsets, {2})
        self.assertEqual(search.solve().score, 8)
        self.assertEqual(search.solve(policy="greedy"), search.solve())
        impossible = ChainSearch(stages, profile(), key_cap=0, start="P", end="P")
        for solve in (impossible.solve, impossible.exhaustive):
            with self.assertRaises(Infeasible):
                solve()

    def test_level_changes_the_price_of_a_suffix(self):
        p = profile()
        p["prices"][1]["mul"] = 20
        search = ChainSearch([[edge("P", "P", 1), edge("P", "P", 2, depth=2)],
                              [edge("P", "P", 1)]], p, start="P", end="P")
        self.assertEqual(search.solve().score, 3)
        self.assertEqual(search.solve().states[1].scale, 3)
        self.assertEqual(search.solve(policy="greedy").score, 21)
        tight = ChainSearch(search.stages, p, start="P", end="P", reserve=2)
        self.assertEqual(tight.solve().score, 21)

    def test_random_oracle_with_variable_depth_and_key_budgets(self):
        rng = random.Random(2033)
        possible = 0
        for _ in range(125):
            p = profile(depth=6)
            for row in p["prices"]:
                row["mul"] = rng.randrange(1, 10)
            stages = [[edge(rng.choice("AB"), rng.choice("AB"), rng.randrange(10),
                            rng.sample(range(1, 5), rng.randrange(3)), rng.randrange(1, 3))
                       for _ in range(6)] for _ in range(4)]
            search = ChainSearch(stages, p, start="A", end="B", reserve=rng.randrange(3),
                                 key_cap=rng.choice([None, 0, 1, 2, 3]))
            try:
                oracle = search.exhaustive()
            except Infeasible:
                with self.assertRaises(Infeasible):
                    search.solve()
                continue
            possible += 1
            self.assertEqual(search.solve().score, oracle.score)
            self.assertGreaterEqual(search.solve(policy="greedy").score, oracle.score)
        self.assertTrue(0 < possible < 125)

    def test_resource_limit_does_not_return_partial_optimum(self):
        stages = [[edge("A", "A", 2), edge("A", "A", 1)]]
        search = ChainSearch(stages, profile(), start="A", end="A", limit=1)
        for solve in (search.solve, search.exhaustive):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                solve()
        for opts in (dict(reserve=5), dict(key_cap=-1), dict(limit=0)):
            with self.assertRaises(ValueError):
                ChainSearch(stages, profile(), **opts)
        for change in (dict(scales=[1]), dict(mode="FIXED"), dict(prices=[{"mul": -1}]*5)):
            with self.assertRaises(ValueError):
                ChainSearch(stages, profile() | change)


class ChainTests(unittest.TestCase):
    def check_all(self, chain):
        seen = set()
        for path in chain.search.enumerate_paths():
            with self.subTest(path=path.label()):
                plan = chain.compile(path)
                self.assertEqual(plan.graph.counts().depth, path.states[-1].level)
                src, program, _ = chain.export(path)
                self.assertIsNone(difference(src, program))
                seen.update((e.src, e.via, e.dst, e.kernel) for e in path.edges)
        self.assertEqual(chain.choose().score, chain.choose("exhaustive").score)
        return seen

    def test_sparse_shifted_and_masked_conversions(self):
        w = np.arange(16).reshape(4, 4)-5
        w[np.arange(4), (np.arange(4)+1) % 4] = 0
        chain = Chain(source_for([w, "square", w.T], 4, 1), profile(), widths=(1, 2, 3))
        seen = self.check_all(chain)
        for r in ("shift2", "shift4"):
            self.assertIn(("periodic", r, "periodic", "diagonal"), seen)
            self.assertIn((r, "periodic", "periodic", "diagonal"), seen)
            self.assertIn((r, r, "periodic", "diagonal"), seen)

    def test_rectangular_and_spare_slots(self):
        for m in (3, 4):
            w = np.arange(m*16).reshape(-1, 4)-3
            chain = Chain(source_for([w, "square", w.T], 4, 2), profile(32), widths=(2, 3))
            seen = self.check_all(chain)
            self.assertIn(("stripes", "stripes", "periodic", "diagonal"), seen)
            self.assertIn(("blocks", "blocks", "periodic", "split"), seen)
            self.assertEqual(chain.choose("standard").states[-1].level, 4)
            self.assertEqual(chain.choose("hand").states[-1].level, 3)

    def test_zero_matrix_and_nonzero_cyclic_tail(self):
        for w in (np.zeros((4, 4), int), np.roll(np.eye(4, dtype=int), -1, axis=1)):
            chain = Chain(source_for([w], 4, 1), profile(), reserve=3, widths=(3,))
            self.check_all(chain)
            self.assertEqual(chain.compile(chain.choose()).graph.counts().products, 1)

    def test_screen_and_square_at_entry(self):
        src = source_for(["square", -np.eye(4)], 4, 1)
        chain = Chain(src, profile(), input_bound=2, range_limit=4)
        self.assertEqual(chain.peaks, [2, 4, 4])
        chain.compile(chain.choose())
        for opts in (dict(input_bound=2, range_limit=3), dict(range_limit=3),
                     dict(input_bound=float("inf")), dict(input_bound=-1)):
            with self.assertRaises(ValueError):
                Chain(src, profile(), **opts)

    def test_reject_mismatched_path_or_emitter(self):
        src = source_for([np.eye(4)], 4, 1)
        chain = Chain(src, profile())
        path = chain.choose()
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            chain.compile(replace(path, score=0))
        with self.assertRaisesRegex(ValueError, "outside"):
            chain.compile(replace(path, edges=(edge("A", "B", 0),)))
        with patch("slotopt.chain.graph_charges", return_value={}):
            with self.assertRaisesRegex(ValueError, "schedule"):
                chain.compile(path)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "export"
            plan = chain.compile(path, output=dest)
            self.assertEqual(plan.ids, chain.compile(path).ids)
            with self.assertRaises(FileExistsError):
                chain.compile(path, output=dest)

    def test_unsupported_source_and_infeasible_constraints(self):
        src = source_for([np.ones((4, 4))], 4, 1)
        for opts in (dict(key_cap=0), dict(reserve=4)):
            with self.assertRaises(Infeasible):
                Chain(src, profile(), **opts).choose()
        for p in (profile(32), profile() | dict(unit="ms")):
            with self.assertRaises(ValueError):
                Chain(src, p)
        for bad in (src | dict(outputs=[]), src | dict(nodes=[dict(op="add", args=[0, 0])]),
                    source_for([np.ones((8, 4))], 4, 1),
                    source_for([np.ones((12, 4)), np.eye(12), np.ones((4, 12))], 4, 1)):
            with self.assertRaises(ValueError):
                Chain(bad, profile())
        for widths in ([], [5], [0]):
            with self.assertRaises(ValueError):
                Chain(src, profile(), widths=widths)
