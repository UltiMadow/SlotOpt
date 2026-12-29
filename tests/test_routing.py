from dataclasses import replace
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.routes import audit_routes
from slotopt.compiler import Layout
from slotopt.ir import Builder
from slotopt.routing import RouteError, verify_routes, weight_labels
from slotopt.schedule import Case, candidates, compile_case
from slotopt.stacked import compile_stacked
from slotopt.verify import verify


def change_first(graph, kind, f):
    ops = list(graph.ops)
    i = next(i for i, op in enumerate(ops) if op.kind == kind)
    ops[i] = f(ops[i])
    return replace(graph, ops=tuple(ops))


class TestRouting(unittest.TestCase):
    def test_against_rational_checker(self):
        rng = np.random.default_rng(103)
        for n in (2, 4, 8):
            slots, batch = n*n*2, 2
            w = rng.integers(-5, 6, (3, n, n))
            for fixed in (False, True):
                for p in candidates(n, batch, slots, fixed=fixed, shifted=fixed,
                                    gather_width=2 if fixed else 0):
                    shape = Layout(n, batch, slots, p.r)
                    boundary = Layout(n, batch, slots) if fixed else shape
                    labelled = compile_case(weight_labels(n), shape, p)
                    graph = compile_case(w, shape, p)
                    result = verify_routes(labelled, boundary, concrete=graph, weights=w)
                    self.assertTrue(result.substitutions_checked)
                    self.assertEqual(result.terms, 3*n*slots)
                    self.assertEqual(result.weight_entries, graph.counts().products*slots)
                    self.assertIsNone(verify(graph, w, boundary))

    def test_label_lane_and_output_faults(self):
        shape = Layout(4, 2, 16)
        graph = compile_case(weight_labels(4), shape, Case(1, 4))
        self.assertFalse(verify_routes(graph, shape).substitutions_checked)
        wrong = change_first(graph, "mul", lambda op: replace(op, weights=(2,) + op.weights[1:]))
        with self.assertRaisesRegex(RouteError, "wrong weight label"):
            verify_routes(wrong, shape)
        swapped = replace(graph, outputs=graph.outputs[::-1])
        with self.assertRaisesRegex(RouteError, "wrong weight label"):
            verify_routes(swapped, shape)
        crossed = change_first(graph, "rotate", lambda op: replace(op, shift=1))
        with self.assertRaisesRegex(RouteError, "wrong token"):
            verify_routes(crossed, shape)
        # Tied projections can hide a swapped output on a fixed-weight test.
        tied = np.ones((3, 4, 4), dtype=int)
        fixed_graph = compile_case(tied, shape, Case(1, 4))
        self.assertIsNone(verify(replace(fixed_graph, outputs=fixed_graph.outputs[::-1]), tied, shape))

    def test_holes_and_duplicates(self):
        shape = Layout(2, 1, 2)
        b = Builder(2)
        diagonal = b.mul(0, [1, 4])
        with self.assertRaisesRegex(RouteError, "exactly 2"):
            verify_routes(b.finish(diagonal), shape)
        with self.assertRaisesRegex(RouteError, "duplicate feature"):
            verify_routes(b.finish(b.add(diagonal, diagonal)), shape)
        tagged = compile_case(weight_labels(4), Layout(4, 2, 16, 2), Case(2, 2, fixed=True))
        damaged = change_first(tagged, "mask", lambda op: replace(op, weights=(0,)*16))
        with self.assertRaisesRegex(RouteError, "missing input"):
            verify_routes(damaged, Layout(4, 2, 16))

    def test_substitution_and_topology(self):
        shape, source = Layout(8, 2, 128, 4), Layout(8, 2, 128)
        p = Case(4, 2, fixed=True, shifted=True, gather_width=2)
        tagged = compile_case(weight_labels(8), shape, p)
        w = np.linspace(-1, 1, 3*8*8).reshape(3, 8, 8)
        actual = compile_case(w, shape, p)
        verify_routes(tagged, source, concrete=actual, weights=w)
        def change_value(op):
            return replace(op, weights=(np.nextafter(op.weights[0], 2.),) + op.weights[1:])
        broken = change_first(actual, "mul", change_value)
        with self.assertRaisesRegex(RouteError, "incorrect weight substitution"):
            verify_routes(tagged, source, concrete=broken, weights=w)
        changed = change_first(actual, "rotate", lambda op: replace(op, shift=1))
        with self.assertRaisesRegex(RouteError, "operation or operands"):
            verify_routes(tagged, source, concrete=changed, weights=w)
        changed = change_first(actual, "mask", lambda op: replace(op, weights=(0,)*128))
        with self.assertRaisesRegex(RouteError, "mask changed"):
            verify_routes(tagged, source, concrete=changed, weights=w)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify_routes(tagged, source, concrete=actual)
        with self.assertRaisesRegex(ValueError, "integer weight label"):
            verify_routes(actual, source)
        with self.assertRaisesRegex(ValueError, "budget"):
            verify_routes(tagged, source, budget=1)

    def test_unsupported_grammar(self):
        shape = Layout(1, 1, 1)
        b = Builder(1)
        first = b.mul(0, [1])
        with self.assertRaisesRegex(ValueError, "nested"):
            verify_routes(b.finish(b.mul(first, [1])), shape)
        b = Builder(1)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            verify_routes(b.finish(b.mul(b.add(0, 0), [1])), shape)
        b = Builder(1)
        with self.assertRaisesRegex(ValueError, "mixed"):
            verify_routes(b.finish(b.add(b.mul(0, [1]), 0)), shape)
        with self.assertRaisesRegex(RouteError, "unweighted"):
            verify_routes(Builder(1).finish(0), shape)

    def test_all_mask_pairs_against_exact_checker(self):
        shape = Layout(1, 2, 4)
        # Rotate one masked path by one two-token tile, then add the other.
        # The same weight product can reach every output along either path.
        valid = 0
        for x, y in product(product((0, 1), repeat=4), repeat=2):
            b = Builder(4)
            w = b.mul(0, [1]*4)
            a = b.rotate(b.mul(w, x, mask=True), 2)
            c = b.mul(b.mul(w, y, mask=True), [1]*4, mask=True)
            graph = b.finish(b.add(a, c))
            if verify(graph, weight_labels(1, 1), shape) is None:
                valid += 1
                self.assertEqual(verify_routes(graph, shape).terms, 4)
            else:
                with self.assertRaisesRegex(RouteError, "duplicate|missing"):
                    verify_routes(graph, shape)
        self.assertEqual(valid, 16)

    def test_stacked_against_exact_checker(self):
        rng = np.random.default_rng(733)
        for n in (2, 4, 8):
            shape = Layout(n, 2, 16*n)
            labels = weight_labels(n)
            w = rng.integers(-5, 6, labels.shape)
            for width in range(1, n+1):
                tagged = compile_stacked(labels, shape, width)
                actual = compile_stacked(w, shape, width)
                result = verify_routes(tagged, shape, concrete=actual, weights=w)
                self.assertEqual(result.weight_entries, n*shape.slots)
                self.assertIsNone(verify(actual, w, shape))

    def test_output_mask_faults(self):
        shape = Layout(8, 2, 128)
        labels = weight_labels(8)
        tagged = compile_stacked(labels, shape, 3)
        w = np.linspace(-1, 1, labels.size).reshape(labels.shape)
        actual = compile_stacked(w, shape, 3)
        # Losing position 67 before broadcast affects output slots 19, 35, 51 and 67.
        def hole(op):
            mask = list(op.weights)
            mask[67] = 0
            return replace(op, weights=tuple(mask))
        broken = change_first(tagged, "mask", hole)
        with self.assertRaisesRegex(RouteError, "slot 19: missing feature"):
            verify_routes(broken, shape)
        self.assertEqual(verify(broken, labels, shape).slot, 19)
        with self.assertRaisesRegex(RouteError, "mask changed"):
            verify_routes(tagged, shape, concrete=change_first(actual, "mask", hole), weights=w)
        swapped = change_first(tagged, "mask", lambda op: replace(
            op, weights=op.weights[32:] + op.weights[:32]))
        with self.assertRaisesRegex(RouteError, "wrong weight label"):
            verify_routes(swapped, shape)
        self.assertIsNotNone(verify(swapped, labels, shape))

    def test_path_budget_with_shared_masked_branch(self):
        b = Builder(4)
        value = b.mul(0, [1]*4)
        empty = b.mul(value, [0]*4, mask=True)
        for _ in range(6):
            empty = b.add(empty, empty)
        graph = b.finish(b.add(value, empty))
        self.assertEqual(verify_routes(graph, Layout(1, 1, 4)).terms, 4)
        with self.assertRaisesRegex(ValueError, "path work budget"):
            verify_routes(graph, Layout(1, 1, 4), budget=64)

    def test_controls_audit(self):
        original = Path(__file__).resolve().parents[1] / "results"
        audit_routes(original, controls=True)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "phase15/routes.csv"
            dest.parent.mkdir()
            records = (original / "phase15/routes.csv").read_text()
            dest.write_text(records.replace(",True,4096,", ",False,4096,", 1))
            with self.assertRaisesRegex(ValueError, "coverage"):
                audit_routes(Path(tmp), controls=True)

    def test_coverage_audit(self):
        original = Path(__file__).resolve().parents[1] / "results"
        audit_routes(original)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for rel in ("phase10/design.json", "phase11/design.json", "phase12/routes.csv"):
                target = dest / rel
                target.parent.mkdir()
                target.write_bytes((original / rel).read_bytes())
            rows = target.read_text().splitlines()
            target.write_text("\n".join(rows[:-1]))
            with self.assertRaisesRegex(ValueError, "coverage"):
                audit_routes(dest)
