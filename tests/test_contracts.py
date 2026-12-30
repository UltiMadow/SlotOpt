"""Independent boundary oracles and mutations for the packed FFN study."""

import unittest
from dataclasses import replace

import numpy as np

from examples.ffn_layout_probe import down, up
from slotopt.compiler import Layout, lower_projections
from slotopt.contracts import (ANY, ZERO, Contract, Value, adjacent, check_outputs,
                               periodic, shifted, stacked)
from slotopt.ir import Builder
from slotopt.runtime import Plain, Prepared
from slotopt.schedule import replicate_input
from slotopt.stacked import compile_stacked, compile_stacked_packed
from slotopt.verify import Symbolic


def run(graph, x):
    return Prepared(graph, Plain())(x)


class TestContracts(unittest.TestCase):
    def test_input_conversion_and_consumption(self):
        for n, r in ((2, 1), (3, 1), (4, 2), (8, 4)):
            layout = Layout(n, 2, 4*n*2, r)
            x = np.arange(1, 2*n+1).reshape(n, 2)
            w = np.arange(n*n).reshape(n, n)
            tiled = np.tile(x.ravel(), 4)
            periodic("x", layout).check(tiled, {"x": x})
            for offset, contract in ((False, adjacent), (True, shifted)):
                builder = Builder(layout.slots)
                reg = replicate_input(builder, layout, shifted=offset)
                converted, = run(builder.finish(reg), tiled)
                contract("x", layout).check(converted, {"x": x})
                if not offset:
                    np.testing.assert_array_equal(converted, layout.pack(x))
                ys = lower_projections(builder, reg, [w], layout, 1, shifted=offset)
                check_outputs([periodic("y", layout)], run(builder.finish(*ys), tiled),
                              {"y": w @ x})

    def test_packed_output_order_and_separated_api(self):
        # Explicit expected orders are independent of the emitter's table.
        orders = [(0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 2, 1), (0, 1, 2, 3)]
        layout = Layout(3, 2, 48)
        x = np.arange(1, 7).reshape(3, 2)
        for count, blocks in enumerate(orders, 1):
            w = np.arange(1, 9*count+1).reshape(count, 3, 3)
            h = w @ x
            graph = compile_stacked_packed(w, layout, 2)
            self.assertEqual((len(graph.outputs), graph.counts().masks), (1, 0))
            check_outputs([stacked("h", layout, blocks)], run(graph, layout.pack(x)),
                          {"h": h.reshape(-1, 2)})
            separated = run(compile_stacked(w, layout, 2), layout.pack(x))
            specs = [periodic(str(j), layout) for j in range(count)]
            data = {str(j): matrix for j, matrix in enumerate(h)}
            check_outputs(specs, separated, data)
            if count > 1:
                with self.assertRaisesRegex(ValueError, "output 0, slot 0"):
                    check_outputs(specs, separated[::-1], data)

    def test_bad_declarations_and_public_any(self):
        for slots in ((), (None,), [ZERO]):
            with self.assertRaises(ValueError):
                Contract(slots)
        for bad in (("", 0, 0), ("h", -1, 0), ("h", 0, True)):
            with self.assertRaises(ValueError):
                Value(*bad)
        with self.assertRaisesRegex(ValueError, "whole groups"):
            stacked("x", Layout(2, 1, 4))
        with self.assertRaisesRegex(ValueError, "block IDs"):
            stacked("x", Layout(2, 1, 8), (0, 1, 2, 4))
        with self.assertRaisesRegex(ValueError, "missing logical element"):
            Contract((Value("x", 2, 0),)).check([1], {"x": [[1]]})
        with self.assertRaisesRegex(ValueError, "number of outputs"):
            check_outputs([], [], {})
        spec = Contract((ZERO, ANY))
        spec.check([0, 81], {})
        with self.assertRaisesRegex(ValueError, "slot 1: unspecified"):
            check_outputs([spec], [[0, 0]], {})
        with self.assertRaisesRegex(ValueError, "slot 0: .*expected 0, got 1"):
            spec.check([1, 0], {})

    def test_wrong_token_and_inconsistent_copy(self):
        layout = Layout(2, 2, 8)
        x = np.array([[3, 4], [7, 8]])
        contract = periodic("x", layout)
        builder = Builder(8)
        bad = builder.finish(builder.rotate(0, 1))
        with self.assertRaisesRegex(ValueError, "slot 0: .*token=0.*expected 3, got 4"):
            check_outputs([contract], run(bad, layout.pack(x)), {"x": x})
        packed = layout.pack(x)
        packed[6] += 1
        with self.assertRaisesRegex(ValueError, "slot 6: .*expected 7, got 8"):
            contract.check(packed, {"x": x})

    def test_wrong_pre_rotation(self):
        # At n=3, b=2 the last group contains just k=2. Its diagonal was
        # pre-rotated right by 2 slots. Move it left by 4 to invert that step.
        w = np.arange(1, 37).reshape(12, 3)
        graph = up(w, 1, 2)
        ops = list(graph.ops)
        i = max(j for j, op in enumerate(ops) if op.kind == "mul")
        ops[i] = replace(ops[i], weights=tuple(np.roll(ops[i].weights, -4)))
        broken = replace(graph, ops=tuple(ops))
        layout = Layout(3, 1, 12)
        x = np.arange(1, 4).reshape(3, 1)
        with self.assertRaisesRegex(ValueError, "output 0, slot 0: .*expected 14"):
            check_outputs([stacked("h", layout)], run(broken, layout.pack(x)), {"h": w @ x})

    def test_all_packed_basis_maps(self):
        for n in (2, 3, 4, 8):
            w = np.arange(1, 4*n*n+1).reshape(4*n, n)
            u = -w.T
            for batch in (1, 2):
                eye = np.eye(batch, dtype=object)
                x = np.tile(np.eye(n*batch, dtype=object), (4, 1))
                h = np.eye(4*n*batch, dtype=object)
                for b in range(1, n+1):
                    with self.subTest(n=n, batch=batch, b=b):
                        top = Prepared(up(w, batch, b), Symbolic())(x)[0]
                        bottom = Prepared(down(u, batch, b), Symbolic())(h)[0]
                        np.testing.assert_array_equal(top, np.kron(w, eye))
                        np.testing.assert_array_equal(bottom, np.tile(np.kron(u, eye), (4, 1)))

    def test_missing_block_carry(self):
        w = np.zeros((8, 2), dtype=int)
        u = np.zeros((2, 8), dtype=int)
        w[0, 0] = u[1, 0] = 1
        x = np.tile([1, 0], 4)
        h, = run(up(w, 1, 2), x)
        ref = u @ ((w @ x[:2])**2)
        good, = run(down(u, 1, 2), h**2)
        bad, = run(down(u, 1, 2, omit_carry=True), h**2)
        np.testing.assert_array_equal(good, np.tile(ref, 4))
        self.assertEqual((good[1], bad[1]), (1, 0))

    def test_partial_sums_must_be_complete_before_square(self):
        # A concrete warning for Phase 18. Basis checks alone miss the cross term.
        def results(x):
            return sum(x)**2, sum(v*v for v in x)

        for basis in ([1, 0], [0, 1]):
            self.assertEqual(results(basis), (1, 1))
        self.assertEqual(results([1, 1]), (4, 2))
