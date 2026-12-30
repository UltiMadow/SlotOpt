"""Differential and diagnostic regression tests for real external graphs."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys
import unittest

from benchmarks.phase24.audit import bounded
from benchmarks.phase24.cases import block, branch, consecutive, linear, source
from benchmarks.phase26.cases import CFG, DATA, inventory
from benchmarks.phase26.diagnose import check, exact, read_case, report
from benchmarks.phase26.profile import summarize
from benchmarks.phase26.smoke import snapshots
from benchmarks.phase26.study import audit, fanout, zero_dag
from slotopt.affine import validate_affine
from slotopt.bridge import VerifiedPlan
from slotopt.replay import load
from slotopt.validation import Checker, Invalid, validate


EXAMPLES = Path("examples/phase26")
CAPTURE = load(DATA/"rotom.json")


def different_parents():
    # r2 is interpreted relative to r0 in the second block and to r1
    # in the third block. The physical slots agree, the logical rows differ.
    swap = [[0, 1], [1, 0]]
    identity = [[1, 0], [0, 1]]
    src = source([0, 1], 2, 1, [linear(0, swap), linear(0, identity), linear(1, swap)], [0, 1])
    src["outputs"].insert(0, dict(node=2, slots=[0, 1]))
    ops = [["rotate", 0, 1], ["rotate", 1, 1], ["mask", 2, [1, 1]]]
    return (src, dict(version=1, width=2, ops=ops, outputs=[2, 3]),
            dict(version=3, blocks=[block(i, [0, 1]) for i in (1, 2, 3)]))


class SummaryTests(unittest.TestCase):
    def compare(self, case, status):
        path = validate(*case)
        stats = {}
        memo = validate(*case, strategy="memo", stats=stats)
        self.assertEqual((path.status, path.detail), (memo.status, memo.detail))
        self.assertEqual(status, memo.status)
        return stats

    def test_distinct_boundaries(self):
        c = different_parents()
        self.compare(c, "ACCEPT")
        c[0]["nodes"][2]["weights"] = [[1, 0], [0, 1]]
        self.compare(c, "REJECT")
        self.assertNotEqual(*exact(c))

    def test_no_cross_snapshot_reuse(self):
        c = consecutive()
        checker = Checker(CFG["budget"], "memo")
        checker.check(*c)
        c[1]["ops"][0][2] = 5
        with self.assertRaises(Invalid):
            checker.check(*c)
        self.compare(c, "REJECT")

    def test_distinct_occurrences_not_deletion_of_duplicates(self):
        c = fanout(2)
        c[1]["ops"][1] = ["add", 1, 1]
        self.assertGreater(self.compare(c, "REJECT")["fallbacks"], 0)
        c = fanout(2)
        c[0]["input"][1] = 0
        self.compare(c, "REJECT")

    def test_lane_and_any(self):
        c = consecutive(batch=2)
        c[1]["ops"][0][2] = 33
        self.compare(c, "REJECT")
        self.assertIn("wrong token", validate(*c, strategy="memo").detail)
        self.compare(branch("unsafe"), "REJECT")
        self.assertIn("r4[1]", validate(*branch("unsafe"), strategy="memo").detail)

    def test_shared_slice_does_not_cache_a_verdict(self):
        c = fanout(4)
        counts = self.compare(c, "ACCEPT")
        self.assertEqual(counts["hits"], 3)
        self.assertEqual(counts["slice_hits"], 3)
        c[0]["nodes"][-1]["weights"][0][0] = 0
        self.compare(c, "REJECT")

    def test_rewiring_cannot_bypass_checked_boundary(self):
        c = branch("shared")
        self.compare(c, "ACCEPT")
        c[1]["ops"][11][1] = 0
        self.compare(c, "REJECT")
        self.assertIn("origin", validate(*c, strategy="memo").detail)

    def test_unknown_is_not_approval(self):
        c = zero_dag(32)
        self.assertEqual(validate(*c, budget=100000).status, "UNKNOWN")
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            VerifiedPlan.from_case(c, budget=100000)
        v = validate(*c, strategy="memo")
        self.assertEqual(v.status, "ACCEPT")
        self.assertLess(v.work, 200)
        self.assertEqual(VerifiedPlan.from_case(c, strategy="memo", budget=v.work).work, v.work)
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            VerifiedPlan.from_case(c, strategy="memo", budget=v.work-1)
        self.assertEqual(validate(*c, strategy="typo").status, "UNKNOWN")

    def test_corrupt_op_cannot_be_hidden_by_zero(self):
        c = zero_dag(5)
        c[1]["ops"][0] = ["mul", 0, [0]]
        self.compare(c, "REJECT")
        c[1]["ops"][0] = ["mask", 0, [False]]
        self.compare(c, "REJECT")

    def test_unweighted_route_does_not_skip_tags(self):
        c = read_case(EXAMPLES/"same-value-label")
        self.compare(c, "REJECT")
        self.assertIn("expected label", validate(*c, strategy="memo").detail)

    def test_four_slot_differential(self):
        count = 0
        for _, c in bounded():
            a, b = exact(c)
            self.compare(c, "ACCEPT" if a == b else "REJECT")
            count += 1
        self.assertEqual(count, 1536)


class AffineTests(unittest.TestCase):
    def test_rebased_permutation_has_no_fake_instruction(self):
        c = CAPTURE["affine"]["unary-permute-then-add"]
        pair = deepcopy((c["source"], c["program"]))
        self.assertEqual(len(pair[1]["ops"]), 1)
        self.assertEqual(validate_affine(*pair).status, "ACCEPT")
        self.assertEqual(*exact(pair))
        pair[0]["input"][:2] = pair[0]["input"][:2][::-1]
        self.assertEqual(validate_affine(*pair, strategy="memo").status, "REJECT")
        self.assertNotEqual(*exact(pair))

    def test_affine_padding_and_constants(self):
        c = read_case(EXAMPLES/"padding-bias-reference")
        self.assertEqual(check(c).status, "ACCEPT")
        for value in (True, 1, 1e-200, float("nan")):
            bad = deepcopy(c)
            bad[1]["ops"][-1][-1][1] = value
            self.assertEqual(check(bad, strategy="memo").status, "REJECT")
        self.assertEqual(check(c, strategy="memo", budget=1).status, "UNKNOWN")

    def test_affine_input_and_output_binding(self):
        for kind in ("skip", "padding", "register", "trailing", "constant", "rotation"):
            c = read_case(EXAMPLES/"padding-bias-reference")
            src, prog = c
            if kind == "skip":
                prog["ops"][-1][1] = 0
            if kind == "padding":
                src["output"][1] = "any"
            if kind == "register":
                prog["outputs"] = [True]
            if kind == "trailing":
                prog["ops"].append(["mask", 0, [0]*64])
            if kind == "constant":
                src["bias"][0] += 1
            if kind == "rotation":
                prog["ops"][0][2] = 5
            self.assertEqual(check(c).status, "REJECT", kind)


class DiagnosticTests(unittest.TestCase):
    def test_wrong_rotation(self):
        bad = read_case(EXAMPLES/"wrong-rotation")
        ref = read_case(EXAMPLES/"wrong-rotation-reference")
        d = report(bad, ref)
        self.assertEqual(d["effect"], "CHANGED")
        self.assertEqual(d["location"]["path"], [(9, 0), (8, 0), (7, 0)])
        self.assertEqual(d["location"]["expected_reads"], [(5, 8)])
        self.assertEqual(d["location"]["actual_reads"], [(5, 4)])
        self.assertEqual(d["difference"]["example"], dict(nonzero=[(16, 1)], expected="1", actual="0"))
        self.assertIsNone(report(bad)["location"])
        self.assertEqual(report(bad, ref, budget=1)["effect"], "UNASSESSED")

    def test_no_comparison_across_sources(self):
        ref = read_case(EXAMPLES/"wrong-rotation-reference")
        bad = read_case(EXAMPLES/"wrong-rotation")
        with self.assertRaises(ValueError):
            report(ref, bad)
        with self.assertRaises(ValueError):
            report(bad, consecutive())
        self.assertIsNone(report(branch("unsafe"), branch("strict"))["location"])

    def test_corrupt_evidence_with_unchanged_output(self):
        d = report(read_case(EXAMPLES/"same-value-label"),
                   read_case(EXAMPLES/"same-value-label-reference"))
        self.assertEqual(d["effect"], "EQUAL")
        self.assertEqual(d["verdict"]["status"], "REJECT")
        self.assertIsNone(d["location"])

    def test_replay_cli_and_diagnose_cli(self):
        root = EXAMPLES/"wrong-rotation"
        cli = [sys.executable, "-S", "-m", "slotopt.replay",
               *(root/(s+".json") for s in ("source", "program", "witness"))]
        proc = subprocess.run(cli+["--strategy", "memo", "--stats"], capture_output=True)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["stats"]["fallbacks"], 1)
        proc = subprocess.run([sys.executable, "-m", "benchmarks.phase26.diagnose",
                               root, "--reference", EXAMPLES/"wrong-rotation-reference"],
                              capture_output=True)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["location"]["register"], 7)


class AuditTests(unittest.TestCase):
    def test_frozen_populations_and_mutations(self):
        rows, mutations, examples, findings, summary = audit(CAPTURE)
        self.assertEqual(len(rows), 39+22+84+14)
        self.assertEqual(len(mutations), 531)
        self.assertEqual(summary["changed"], dict(total=405, localized=405))
        self.assertEqual(summary, load(DATA/"checked/summary.json"))
        self.assertEqual(json.loads(json.dumps(findings)), load(DATA/"checked/diagnostics.json"))
        for name, triple in examples.items():
            self.assertEqual(tuple(triple), read_case(EXAMPLES/name))
        for _, name, _, _ in inventory(CAPTURE):
            self.assertFalse(name.startswith(("square_strided_slice", "residual_two_slices")))

    def test_timing_denominators(self):
        with (DATA/"optimized/times.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 423)
        for row in rows:
            for k in ("median_ns", "peak_bytes"):
                row[k] = int(row[k])
        self.assertEqual(summarize(rows), load(DATA/"optimized/summary.json")["groups"])

    def test_execution_log(self):
        run = load(DATA/"ckks.json")
        plans = {(g, n): VerifiedPlan.from_case(c, strategy="memo")
                 for g, n, c in snapshots(CAPTURE)}
        for row in run["runs"]:
            plan = plans.pop((row["group"], row["name"]))
            self.assertEqual(list(plan.ids), row["ids"])
            self.assertEqual(len(plan.graph.ops), row["steps"])
            self.assertLessEqual(row["max_abs_error"], run["settings"]["tolerance"])
        self.assertEqual(len(run["runs"]), 126)
        self.assertFalse(plans)
        self.assertEqual(run["maximum"], max(r["max_abs_error"] for r in run["runs"]))
