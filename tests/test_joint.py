from collections import Counter
import csv
from dataclasses import replace
import json
from math import isqrt
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from benchmarks import joint
from benchmarks.audit import audit_joint, records
from slotopt.compiler import Layout
from slotopt.schedule import Case, candidates, choose, compile_case, estimate


ROOT = Path(__file__).resolve().parents[1] / "results"
COSTS = dict(rot0=7, rot1=5, rot2=4, mul0=1.4, mul1=1.1, add1=.3, add2=.2,
             prep0=3.5, prep1=2.3, fast0=3, fast1=2)


def graph_price(graph, costs):
    """Count reuse by register identity without consulting the layout or estimator."""
    rotations = Counter(op.args[0] for op in graph.ops if op.kind == "rotate")
    seen = set()
    depth, total = [0], 0
    for op in graph.ops:
        a = op.args[0]
        level = depth[a]
        if op.kind == "rotate":
            if rotations[a] == 1:
                total += costs[f"rot{level}"]
            else:
                if a not in seen:
                    total += costs[f"prep{level}"]
                    seen.add(a)
                total += costs[f"fast{level}"]
        elif op.kind == "add":
            assert level == depth[op.args[1]]
            total += costs[f"add{level}"]
        else:
            total += costs[f"mul{level}"]
            level += 1
        depth.append(level)
    return total


class TestJointSearch(unittest.TestCase):
    def test_reuse_model(self):
        for n in (4, 8, 16):
            slots, batch = 2*n*n, 2
            weights = np.arange(3*n*n).reshape(3, n, n)
            for p in candidates(n, batch, slots, fixed=True, shifted=True, gather_width=isqrt(n)):
                graph = compile_case(weights, Layout(n, batch, slots, p.r), p)
                value = estimate(n, batch, slots, p).score(COSTS, "hoisted")
                self.assertAlmostEqual(value, graph_price(graph, COSTS), places=8)

    def test_policy_spaces(self):
        for name, (n, batch) in joint.WORKLOADS.items():
            spec = joint.policy_design(n, batch, COSTS)
            measured = joint.measured(spec)
            selected = {k: measured[v] for k, v in spec["selected"].items()}
            self.assertEqual(len(set(measured)), len(measured))
            all_cases = list(candidates(n, batch, joint.SLOTS, fixed=True, shifted=True,
                                       gather_width=isqrt(n)))
            self.assertTrue(set(measured) <= set(all_cases))
            if n <= 16:
                self.assertCountEqual(measured, all_cases)
            self.assertEqual(selected["default"], Case(1, isqrt(n)))
            self.assertEqual(selected["grouping"].r, 1)
            layout = selected["layout"]
            self.assertEqual(layout.b, min(isqrt(n), n//layout.r))
            self.assertEqual(replace(selected["layout_then_grouping"], b=layout.b), layout)
            other = selected["grouping_then_layout"]
            self.assertEqual(other.b, min(selected["grouping"].b, n//other.r))
            estimates = {p: estimate(n, batch, joint.SLOTS, p) for p in all_cases}
            def rank(p):
                s = estimates[p]
                return (s.score(COSTS, "hoisted"), len(s.offsets), p)
            self.assertEqual(selected["joint"], min(all_cases, key=rank), name)
            p = choose(all_cases, estimates, COSTS, model="hoisted", max_depth=1)
            self.assertEqual(p, selected["grouping"])
            cap = min(len(s.offsets) for s in estimates.values())
            p = choose(all_cases, estimates, COSTS, model="hoisted", max_offsets=cap)
            self.assertEqual(len(estimates[p].offsets), cap)

    def test_stable_tie(self):
        plans = [Case(2, 2, fixed=True), Case(1, 1), Case(1, 2)]
        costs = dict.fromkeys(joint.OPS, 0)
        stats = {p: estimate(4, 1, 16, p) for p in plans}
        best = min(plans, key=lambda p: (len(stats[p].offsets), p))
        self.assertEqual(choose(reversed(plans), stats, costs, model="hoisted"), best)

    def test_replay_and_reject_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source = dest / "phase11"
            shutil.copytree(ROOT / "phase11", source)
            audit_joint(source, dest)
            for file in ("policies.csv", "joint.csv"):
                self.assertEqual((dest / file).read_bytes(), (ROOT / "report" / file).read_bytes())
            self.assertEqual(len(records(dest / "policies.csv")), 8*len(joint.WORKLOADS))
            path = source / "design.json"
            original = path.read_text()
            frozen = json.loads(original)
            picks = frozen["workloads"]["n8-b4"]["selected"]
            picks["joint"] += 1
            path.write_text(json.dumps(frozen))
            with self.assertRaisesRegex(ValueError, "selection"):
                audit_joint(source, dest)
            path.write_text(original)
            calibration = source / "calibration.csv"
            rows = records(calibration)
            for row in rows:
                if row["op"] == "prep1":
                    row["ms"] = "9999"
            with calibration.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "selection"):
                audit_joint(source, dest)
