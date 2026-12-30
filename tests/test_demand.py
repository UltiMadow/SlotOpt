"""Differentiate nominal layout compatibility from actual downstream reads."""

import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np

from examples.ffn_layout_probe import down
from slotopt.compiler import Layout
from slotopt.contracts import ANY, ZERO, Contract, Value, stacked
from slotopt.demand import (Consumer, check_boundary, input_demand,
                            remove_unobserved_mask, slot_demand)
from slotopt.ir import Builder, Op, Program
from slotopt.runtime import Prepared
from slotopt.stacked import compile_stacked_packed
from slotopt.verify import Symbolic


def transfer(graph):
    return Prepared(graph, Symbolic())(np.eye(graph.width, dtype=object))


def support(matrix):
    return set(np.flatnonzero(np.any(matrix != 0, axis=0)))


class TestDemand(unittest.TestCase):
    def test_three_block_producer_to_rectangular_consumer(self):
        # The final tile is an actual nonzero duplicate. Compare the same
        # rectangular kernel with and without an explicit cleanup mask.
        layout = Layout(3, 2, 24)
        w = np.arange(1, 28).reshape(3, 3, 3)
        x = np.arange(1, 7).reshape(3, 2)
        top = compile_stacked_packed(w, layout, 2)
        packed, = Prepared(top, Symbolic())(layout.pack(x).astype(object)[:, None])
        produced = stacked("h", layout, (0, 1, 2, 1))
        h = (w @ x).reshape(9, 2)
        produced.check(packed[:, 0], {"h": h})
        self.assertTrue(np.all(packed[18:] != 0))
        u = np.arange(1, 28).reshape(3, 9)
        bottom = down(np.pad(u, ((0, 0), (0, 3))), 2, 2)
        nominal = stacked("h", layout)
        main = Consumer("down", bottom, nominal)
        self.assertEqual(check_boundary(produced, main), set(range(18)))
        zero = Op("mask", (0,), weights=(1,)*18 + (0,)*6)
        ops = tuple(replace(op, args=tuple(r+1 for r in op.args)) for op in bottom.ops)
        cleaned = Program(24, (zero,) + ops, tuple(r+1 for r in bottom.outputs))
        direct = remove_unobserved_mask(cleaned, 1)
        self.assertEqual(direct, bottom)
        self.assertEqual((cleaned.counts().depth, direct.counts().depth), (2, 1))
        np.testing.assert_array_equal(transfer(cleaned), transfer(direct))
        expected = np.tile((u @ h).ravel(), 4)
        for plan in (cleaned, direct):
            out, = Prepared(plan, Symbolic())(packed)
            np.testing.assert_array_equal(out[:, 0], expected)
        with self.assertRaisesRegex(ValueError, "skip, slot 18"):
            check_boundary(produced, main, Consumer("skip", Builder(24).finish(0), nominal))

    def test_missing_carry_reads_unspecified_slot(self):
        u = np.ones((2, 8), dtype=int)
        u[:, 6:] = 0
        full = stacked("h", Layout(2, 1, 8))
        three = Contract(full.slots[:6] + (ANY, ANY))
        good, bad = (down(u, 1, 2, omit_carry=v) for v in (False, True))
        a, = transfer(good)
        b, = transfer(bad)
        np.testing.assert_array_equal(a, np.tile(u, (4, 1)))
        self.assertEqual((a[1, 6], b[1, 6]), (0, 1))
        self.assertEqual(check_boundary(three, Consumer("good", good, full)), set(range(6)))
        with self.assertRaisesRegex(ValueError, r"bad, slot 6: .*r0\[6\].*output 0"):
            check_boundary(three, Consumer("bad", bad, full))
        for graph, matrix in ((good, a), (bad, b)):
            self.assertEqual(input_demand(graph), support(matrix))

    def test_nonzero_padding_and_all_widths(self):
        rng = np.random.default_rng(177)
        for n in (2, 3, 4, 8):
            u = rng.integers(1, 10, size=(n, 4*n))
            u[:, 3*n:] = 0
            for batch in (1, 2):
                width = 4*n*batch
                start = 3*n*batch
                ref = np.tile(np.kron(u, np.eye(batch, dtype=object)), (4, 1))
                for b in range(1, n+1):
                    graph = down(u, batch, b)
                    matrix, = transfer(graph)
                    np.testing.assert_array_equal(matrix, ref)
                    self.assertEqual(input_demand(graph), set(range(start)))
                    self.assertEqual(input_demand(graph), support(matrix))
                    x = rng.integers(-4, 5, size=(width, 1)).astype(object)
                    clean = x.copy()
                    clean[start:] = 0
                    x[start:] = rng.integers(1, 30, size=(width-start, 1))
                    actual, = Prepared(graph, Symbolic())(x)
                    np.testing.assert_array_equal(actual, ref @ clean)

    def test_partial_observation_and_shared_uses(self):
        builder = Builder(5)
        y = builder.rotate(0, -2)
        z = builder.mul(y, [0, 1, 1, 1, 0], mask=True)
        graph = builder.finish(z, builder.add(0, y), z)
        need = slot_demand(graph, [{1}, {4}, {3}])
        self.assertEqual(need[z], {1, 3})
        self.assertEqual(need[y], {1, 3, 4})
        self.assertEqual(need[0], {4, 1, 2})
        for wrong in (({1},), ({5}, set(), set()), ({-1}, set(), set()),
                      ({True}, set(), set()), (set(), set(), set(), set())):
            with self.assertRaises(ValueError):
                slot_demand(graph, wrong)

    def test_sparse_within_tile_then_residual_read(self):
        layout = Layout(2, 1, 8)
        full = stacked("h", layout)
        sparse = Contract(full.slots[:6] + (ANY, full.slots[7]))
        b = Builder(8)
        main = Consumer("main", b.finish(b.mul(0, [1]*6 + [0, 1])), full)
        self.assertEqual(check_boundary(sparse, main), set(range(8)) - {6})
        b = Builder(8)
        skip = Consumer("skip", b.finish(b.rotate(0, 1)), full)
        self.assertEqual(check_boundary(full, main, skip), set(range(8)))
        for consumers in ((main, skip), (skip, main)):
            with self.assertRaisesRegex(ValueError, r"skip, slot 6: .*rotate r1\[5\].*output 0\[5\]"):
                check_boundary(sparse, *consumers)

    def test_zero_is_distinct_from_value_and_any(self):
        x = Value("x", 0, 0)
        graph = Builder(1).finish(0)
        zero = Consumer("needs zero", graph, Contract((ZERO,)))
        self.assertEqual(check_boundary(Contract((ZERO,)), zero), {0})
        for slot in (x, ANY):
            with self.assertRaisesRegex(ValueError, "slot 0: expected Special.ZERO"):
                check_boundary(Contract((slot,)), zero)
        with self.assertRaisesRegex(ValueError, "expected Special.ANY"):
            check_boundary(Contract((ANY,)), Consumer("undefined", graph, Contract((ANY,))))
        with self.assertRaisesRegex(ValueError, "boundary width"):
            check_boundary(Contract((x, x)), zero)
        with self.assertRaisesRegex(ValueError, "consumer required"):
            check_boundary(Contract((x,)))

    def test_exact_zeros_and_cancellation(self):
        b = Builder(3)
        graph = b.finish(b.mul(0, [0, Fraction(1, 10**400), 1e-300]))
        self.assertEqual(input_demand(graph), {1, 2})
        b = Builder(2)
        graph = b.finish(b.add(0, b.mul(0, [-1, -1])))
        self.assertEqual(input_demand(graph), {0, 1})
        self.assertEqual(support(transfer(graph)[0]), set())

    def test_mask_elision_and_residual_block(self):
        b = Builder(4)
        mask = b.mul(0, [1, 0, 1, 0], mask=True)
        y = b.mul(b.rotate(mask, 1), [0, 3, 0, 2])
        graph = b.finish(y, y)
        new = remove_unobserved_mask(graph, mask)
        self.assertEqual((new.counts().masks, new.counts().depth), (0, 1))
        np.testing.assert_array_equal(transfer(graph), transfer(new))
        branched = b.finish(y, b.add(y, mask))
        with self.assertRaisesRegex(ValueError, "clears demanded slot 1"):
            remove_unobserved_mask(branched, mask)
        for reg in (0, y, -1, 10, True):
            with self.assertRaises(ValueError):
                remove_unobserved_mask(graph, reg)

    def test_serial_masks_cannot_both_disappear(self):
        b = Builder(2)
        m = b.mul(0, [1, 0], mask=True)
        graph = b.finish(b.mul(m, [1, 0], mask=True))
        new = remove_unobserved_mask(graph, m)
        np.testing.assert_array_equal(transfer(graph), transfer(new))
        with self.assertRaisesRegex(ValueError, "clears demanded slot 1"):
            remove_unobserved_mask(new, 1)
        b = Builder(2)
        identity = b.finish(b.mul(0, [1, 1], mask=True))
        self.assertEqual(remove_unobserved_mask(identity, 1), Builder(2).finish(0))

    def test_random_dags_against_independent_basis_oracle(self):
        rng = np.random.default_rng(1753)
        removed = blocked = 0
        for width in (2, 3, 4, 8):
            for _ in range(40):
                b = Builder(width)
                reg = 0
                masks = []
                for _ in range(9):
                    kind = rng.integers(4)
                    if kind == 0:
                        reg = b.rotate(reg, int(rng.integers(1, width)))
                    elif kind == 1:
                        reg = b.add(reg, int(rng.integers(reg+1)))
                    elif kind == 2:
                        reg = b.mul(reg, rng.integers(-2, 3, size=width))
                    else:
                        reg = b.mul(reg, rng.integers(2, size=width), mask=True)
                        masks.append(reg)
                graph = b.finish(reg, int(rng.integers(reg+1)))
                maps = transfer(graph)
                obs = [list(map(int, np.flatnonzero(rng.integers(2, size=width))))
                       for _ in maps]
                exact = set().union(*(support(m[rows]) for m, rows in zip(maps, obs, strict=True)))
                self.assertLessEqual(exact, slot_demand(graph, obs)[0])
                for mask in masks:
                    try:
                        new = remove_unobserved_mask(graph, mask)
                    except ValueError as error:
                        self.assertIn("clears demanded slot", str(error))
                        blocked += 1
                    else:
                        np.testing.assert_array_equal(transfer(new), maps)
                        removed += 1
        self.assertGreater(removed, 0)
        self.assertGreater(blocked, 0)
