"""Independent DAG oracle, sharing controls and adversarial witness mutations."""

from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.chain_search import Infeasible
from slotopt.dag import DAG, calibration, source_for
from slotopt.dag_lowering import lower, recount
from slotopt.replay import load
from slotopt.validation import validate


ROOT = Path(__file__).resolve().parents[1]


def prices(slots=16):
    names = ("mul", "add", "rotate", "prep", "fast", "square")
    return dict(slots=slots, unit="ns", depth=4, scales=[1, 2, 3, 4, 5],
                mode="FLEXIBLEAUTOEXT", prices=[dict(zip(names, [5+i, 2, 8, 4, 5, 11]))
                                               for i in range(5)],
                mixed={f"{a},{b}": 2+abs(a-b)+int(a>b) for a in range(5) for b in range(5)})


def tiny(nodes, outputs, **options):
    return DAG(source_for(4, 1, nodes, outputs), prices(), widths=(1, 2), **options)


W = np.arange(16).reshape(4, 4)-3
U = np.roll(W.T, 1, axis=1)


def oracle(dag):
    """Cartesian product, without DP transitions, caches, prices or liveness state."""
    for choices in product(*dag.stages):
        # Only square preserves the exact input placement. Conversions
        # are single-hop, with at least one periodic endpoint.
        ok = True
        layout = ["periodic"]
        for (op, *args), c in zip(dag.nodes, choices, strict=True):
            need = c.edge.src if c.edge else c.dst
            for p in args:
                if layout[p] != need:
                    if isinstance(op, str) and op == "square":
                        ok = False
                    if "periodic" not in (need, layout[p]):
                        ok = False
            layout.append(c.dst)
        if not ok:
            continue
        case = lower(dag, SimpleNamespace(choices=choices), json.loads(dag._source))
        plan = VerifiedPlan.from_case(case)
        counts = plan.graph.counts()
        if counts.depth > dag.max_level:
            continue
        if dag.key_cap is not None and len(counts.offsets) > dag.key_cap:
            continue
        if difference(*case[:2]) is not None:
            raise AssertionError("wrong polynomial")
        yield choices, recount(plan.graph, dag.prices, dag.mixed)


class DagTests(unittest.TestCase):
    def test_cartesian_oracle_for_complete_small_families(self):
        fixtures = [
            ([(W, 0), ("square", 1), (U, 2), ("add", 0, 3)], [4]),
            ([(W, 0), ("square", 1), (U, 2), ("add", 1, 3)], [4]),
            ([(W, 0), (U, 1), (U.T, 1)], [3, 2]),
            ([("square", 0), (W, 1), (U, 1), ("add", 2, 3)], [4, 2]),
        ]
        for j, (nodes, outputs) in enumerate(fixtures):
            for share in (True, False):
                with self.subTest(j=j, share=share):
                    d = tiny(nodes, outputs, share=share)
                    expected = dict(oracle(d))
                    self.assertTrue(expected)
                    self.assertEqual(expected, {p.choices: p.score for p in d.enumerate_paths()})
                    self.assertEqual(d.solve().score, min(expected.values()))
                    self.assertGreaterEqual(d.solve("greedy").score, d.solve().score)
                    d.compile(d.solve())

    def test_offset_union_and_reserve(self):
        for cap in (0, 2, 3, 4):
            d = tiny([(W, 0), (U, 0)], [1, 2], key_cap=cap, reserve=2)
            scores = dict(oracle(d))
            if scores:
                best = d.solve()
                self.assertEqual(min(scores.values()), best.score)
                self.assertLessEqual(len(best.offsets), cap)
                self.assertEqual(best.offsets, set(d.compile(best).graph.counts().offsets))
            else:
                with self.assertRaises(Infeasible):
                    d.solve()

    def test_hoist_group_switches_price_and_never_confuses_producers(self):
        d = tiny([("square", 0), ("square", 0), (W, 1), (U, 2)], [3, 4], reserve=2)
        paths = list(d.enumerate_paths())
        p = next(p for p in paths if all(c.edge is None or c.edge.baby == 2 for c in p.choices))
        graph = d.compile(p).graph
        regs = [op.args[0] for op in graph.ops if op.kind == "rotate" and op.shift == 1]
        self.assertEqual(regs, [1, 2])
        self.assertIn(1, p.offsets)
        t = tiny([(W, 0), (U, 0)], [1, 2], share=False, reserve=3)
        plan = next(p for p in t.enumerate_paths() if all(c.edge.baby == 2 for c in p.choices))
        # Both outgoing rotations remain distinct, with one hoist group.
        self.assertEqual(sum(o.kind == "rotate" and o.args == (0,)
                             for o in t.compile(plan).graph.ops), 2)

    def test_add_conversion_repeated_input_and_mutations(self):
        d = tiny([(W, 0), ("add", 1, 1)], [2])
        p = next(p for p in d.enumerate_paths() if p.choices[0].dst == "shift2")
        case = d.export(p)
        ops = case[1]["ops"]
        self.assertEqual(ops[-1][1], ops[-1][2])
        self.assertEqual(d.compile(p).graph.counts().masks, 2)
        self.assertIsNone(difference(*case[:2]))
        self.assertEqual(validate(*case, budget=1).status, "UNKNOWN")
        for change in ("mask", "input", "forward", "missing", "constant"):
            bad = deepcopy(case)
            tape = bad[1]["ops"]
            if change == "mask":
                next(o for o in tape if o[0] == "mask")[2][0] ^= 1
            elif change == "input":
                tape[-1][1] = 0
            elif change == "forward":
                tape[-1][1] = len(tape)
            elif change == "missing":
                tape[-1][1] = bad[2]["blocks"][0]["end"]
            else:
                next(o for o in tape if o[0] == "mask")[0] = "mul"
            self.assertEqual(validate(*bad).status, "REJECT", change)

    def test_real_shared_graph_and_corruptions(self):
        src = load(ROOT / "examples/phase21/fork/source.json")
        profile = calibration(ROOT / "results/phase20/calibration.json",
                              ROOT / "results/phase21/additions.json", 64)
        d = DAG(src, profile, widths=(2, 3, 4))
        plan = d.solve()
        case = d.export(plan)
        self.assertEqual(validate(*case).status, "ACCEPT")
        self.assertEqual(validate(*case[:2], case[2] | dict(version=1)).status, "REJECT")
        self.assertEqual(validate(*case[:2], case[2] | dict(version=3)).status, "REJECT")
        self.assertEqual(validate(*case[:2], case[2] | dict(version=4)).status, "UNKNOWN")
        cut = case[2]["blocks"][1]["end"]
        self.assertTrue(any(o[1] < cut for o in case[1]["ops"][cut:]))
        for failure in ("parent", "wire", "tag", "order", "rotation"):
            bad = deepcopy(case)
            src, program, proof = bad
            if failure == "parent":
                src["nodes"][2]["args"] = [2]
            elif failure == "wire":
                next(o for o in program["ops"][cut:] if o[0] == "mul")[1] = 0
            elif failure == "tag":
                proof["blocks"][2]["tags"][0][0] = 0
            elif failure == "order":
                program["outputs"].reverse()
            else:
                next(o for o in program["ops"] if o[0] == "rotate")[2] = 1
            self.assertNotEqual(validate(*bad).status, "ACCEPT", failure)
            with self.assertRaises(ValueError):
                VerifiedPlan.from_case(bad)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            d.compile(replace(plan, score=0))
        with patch("slotopt.dag_lowering.recount", return_value=-1):
            with self.assertRaisesRegex(ValueError, "physical"):
                d.compile(plan)

    def test_wide_fanout_and_ordered_public_values(self):
        w = np.tile(W, (3, 1))
        d = tiny([(w, 0), ("square", 1), (w.T, 2), (-w.T, 2), ("add", 3, 4)], [4, 5, 0])
        p = d.solve()
        self.assertEqual(p.score, d.solve("exhaustive").score)
        self.assertIsNone(difference(*d.export(p)[:2]))
        self.assertEqual(d.compile(p).graph.outputs[-1], 0)
        self.assertEqual(set(dict(p.live)), {4, 5, 0})

    def test_reject_invalid_graphs_and_limits(self):
        for nodes, outputs in [([(W, 1)], [1]), ([(W, 0), (U, 0)], [1]),
                               ([("sub", 0, 0)], [1]), ([(np.tile(W, (3, 1)), 0),
                                                        ("add", 0, 1)], [2])]:
            with self.assertRaises(ValueError):
                tiny(nodes, outputs)
        with self.assertRaisesRegex(RuntimeError, "budget"):
            tiny([(W, 0), (U, 0)], [1, 2], limit=1).solve()
        with self.assertRaises(Infeasible):
            tiny([(W, 0)], [1], reserve=4).solve()
