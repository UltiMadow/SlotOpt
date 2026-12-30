"""Binding and numerical-reference tests that need no CKKS keys."""

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.execution import choose, cost
from benchmarks.polynomials import difference
from benchmarks.validation import hand
from examples.validation_cases import fixture, single, write_case
from slotopt.bridge import VerifiedPlan
from slotopt.compiler import Layout, share_rotations
from slotopt.demand import slot_demand
from slotopt.ir import Builder
from slotopt.routing import verify_routes
from slotopt.runtime import Plain, Prepared
from slotopt.verify import verify


class TestBinding(unittest.TestCase):
    def test_hand_plan_and_immutability(self):
        case = hand()
        p = VerifiedPlan.from_case(case)
        case[1]["ops"][1][2][0] = 99
        case[0]["nodes"][0]["weights"][0][0] = 20
        x = [[2], [1]]
        self.assertEqual(p.graph.ops[1].weights[0], 1)
        with self.assertRaises(FrozenInstanceError):
            p.graph = None
        with self.assertRaises(TypeError):
            p.graph.ops[1].weights[0] = 15
        with self.assertRaises(TypeError):
            replace(p, graph=p.graph)
        self.assertEqual(p.ends, (4, 5, 8))
        self.assertEqual(p.graph.counts().squares, 1)
        self.assertEqual(p.graph.counts().depth, 3)
        np.testing.assert_array_equal(p.reference(x), [[21]*4])
        np.testing.assert_array_equal(Prepared(p.graph, Plain())(p.pack(x)), [[21]*4])

    def test_exactly_once_read_and_after_validation_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_case(Path(tmp)/"case", hand())
            digest = sha256(paths[0].read_bytes()).hexdigest()
            read = Path.read_bytes
            calls = []
            def traced(path):
                calls.append(path)
                return read(path)
            with patch.object(Path, "read_bytes", traced):
                p = VerifiedPlan.from_files(*paths, expected_source=digest)
                paths[1].write_text("{}", encoding="utf-8")
                self.assertEqual(p.ids, VerifiedPlan.from_case(hand()).ids)
                np.testing.assert_array_equal(p.reference([[2], [1]]), [[21]*4])
                self.assertEqual(calls, paths)
            with self.assertRaisesRegex(ValueError, "REJECT"):
                VerifiedPlan.from_files(*paths)

    def test_no_separate_verdict_and_import_fault(self):
        case = hand()
        with self.assertRaisesRegex(ValueError, "source digest"):
            VerifiedPlan.from_case(case, expected_source="0"*64)
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            VerifiedPlan.from_case(case, budget=1)
        case[1]["ops"][0][2] = 2
        with self.assertRaisesRegex(ValueError, "REJECT"):
            VerifiedPlan.from_case(case)
        from slotopt.bridge import _import
        def drift(ins):
            op = _import(ins)
            return replace(op, shift=2) if op.kind == "rotate" else op
        with patch("slotopt.bridge._import", drift):
            with self.assertRaisesRegex(ValueError, "r1: executable instruction changed"):
                VerifiedPlan.from_case(hand())

    def test_precision_and_malformed_inputs(self):
        case = hand()
        v = 2**53+1
        case[0]["nodes"][2]["weights"][0][0] = v
        case[1]["ops"][5][2] = [v, 3, v, 3]
        with self.assertRaisesRegex(ValueError, "represented exactly"):
            VerifiedPlan.from_case(case)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            VerifiedPlan(b'{"v":0,"v":1}', b'{}', b'{}')
        p = VerifiedPlan.from_case(hand())
        for bad in ([1, 2], [[1], [np.nan]], [[True], [False]], [["a"], ["b"]]):
            with self.assertRaises(ValueError):
                p.pack(bad)

    def test_zero_and_unconstrained_input(self):
        case = single(np.array([[3]]), 1, 1)
        case[0]["input"][1] = "any"
        case[0]["outputs"][0]["slots"][1] = "zero"
        case[1]["ops"][0][2][1] = 0
        case[2]["blocks"][0]["slots"][1] = "zero"
        case[2]["blocks"][0]["tags"][0][1] = 0
        p = VerifiedPlan.from_case(case)
        np.testing.assert_array_equal(p.pack([[5]]), [5, 0])
        np.testing.assert_array_equal(p.reference([[5]]), [[15, 0]])

    def test_square_ir_and_linear_checkers(self):
        b = Builder(4)
        s = b.square(0)
        graph = b.finish(b.add(b.rotate(s, 1), b.rotate(s, 1)))
        shared = share_rotations(graph)
        self.assertEqual(shared.counts().rotations, 1)
        self.assertEqual(shared.counts().squares, 1)
        self.assertEqual(shared.counts().depth, 1)
        self.assertEqual(slot_demand(shared, [{1}])[0], {2})
        np.testing.assert_array_equal(Prepared(shared, Plain())([2, 3, 4, 5]), [[18, 32, 50, 8]])
        with self.assertRaisesRegex(ValueError, "square"):
            verify(shared, [np.eye(4)], Layout(4, 1, 4))
        with self.assertRaisesRegex(ValueError, "square"):
            verify_routes(shared, Layout(4, 1, 4))

    def test_split_packed_equal_for_all_small_widths(self):
        for n in (2, 3, 4):
            for blocks in (3, 4):
                scores = {}
                for b in range(1, n+1):
                    for split in (False, True):
                        with self.subTest(n=n, blocks=blocks, b=b, split=split):
                            case = fixture(n=n, blocks=blocks, baby=b, split=split)
                            self.assertIsNone(difference(*case[:2]))
                            p = VerifiedPlan.from_case(case)
                            c = p.graph.counts()
                            score = cost(n, blocks, split, b)
                            self.assertEqual((c.rotations, c.products), (score[0], score[2]))
                            self.assertEqual(c.masks, blocks if split else 0)
                            self.assertEqual(c.depth, 4 if split else 3)
                            scores[split, b] = score
                self.assertEqual(scores[choose(n, blocks)], min(scores.values()))
