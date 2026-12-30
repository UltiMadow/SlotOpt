"""Proof obligations for explicit, unlabelled, unit-weight reductions."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from benchmarks.phase24.audit import audit, examples
from benchmarks.phase24.cases import (WEIGHTED, block, branch, consecutive, legacy,
                                      linear, source, square, upstream)
from benchmarks.polynomials import difference, evaluate, source_maps, target_maps
from slotopt.bridge import VerifiedPlan
from slotopt.replay import load, replay
from slotopt.validation import validate


RESULTS = Path("results/phase24")


def tiny():
    # Both output slots compute x0+x1. Addition may read either order.
    slots = [0, 0]
    src = source([0, 1], 2, 1, [linear(0, [[1, 1]])], slots)
    target = dict(version=1, width=2, ops=[["rotate", 0, 1], ["add", 1, 0]], outputs=[2])
    return src, target, dict(version=3, blocks=[block(2, list(slots))])


class SumRuleTests(unittest.TestCase):
    def refused(self, case, detail, status="REJECT"):
        verdict = validate(*case)
        self.assertEqual(verdict.status, status, verdict)
        self.assertIn(detail, verdict.detail)
        with self.assertRaisesRegex(ValueError, status):
            VerifiedPlan.from_case(case)

    def test_no_implicit_upgrade(self):
        case = tiny()
        self.assertEqual(validate(*case).status, "ACCEPT")
        for version in (1, 2):
            src, target, proof = legacy(case)
            proof["version"] = version
            self.refused((src, target, proof), "expected label")
            proof["blocks"][0]["rule"] = "sum"
            self.refused((src, target, proof), "expected fields")
        for i in (0, 1):
            changed = deepcopy(case)
            changed[i]["version"] = 3
            self.refused(changed, "format version", "UNKNOWN")
        case[2]["blocks"][0]["rule"] = "default"
        self.refused(case, "expected label")

    def test_legacy_first_path_matches_the_rotom_layout(self):
        for width, label in ((64, 49), (256, 57)):
            for compact in (False, True):
                case = consecutive(width, compact=compact)
                self.assertIsNone(difference(*case[:2]))
                self.refused(legacy(case), f"expected label {label}, got None")
                self.assertEqual(validate(*case).status, "ACCEPT")

    def test_sum_is_an_explicit_restricted_language(self):
        for v in (-1, 2, 1e-300, 1.0000000000000002, False):
            case = tiny()
            case[0]["nodes"][0]["weights"][0][1] = v
            self.refused(case, "weight")
        case = tiny()
        case[2]["blocks"][0]["tags"] = [[1, 2]]
        self.refused(case, "empty tags")
        case = square(False)
        case[2]["blocks"][1]["rule"] = "sum"
        self.refused(case, "linear source")
        case = tiny()
        case[2]["blocks"][0]["rule"] = "approximate"
        self.refused(case, "unsupported rule", "UNKNOWN")

    def test_explicit_product_cannot_use_sum_even_when_dead(self):
        case = consecutive()
        target = case[1]
        target["ops"][4][0] = "mul"
        self.assertIsNone(difference(*case[:2]))
        self.refused(case, "explicit mul in sum")
        case = tiny()
        case[1]["ops"] = [["mul", 0, [3, 4]], ["mask", 1, [0, 0]]]
        case[0]["nodes"][0]["weights"] = [[0, 0]]
        self.assertIsNone(difference(*case[:2]))
        self.refused(case, "explicit mul in sum")
        case[1]["ops"][0] = ["mask", 0, [0, 1]]
        self.assertEqual(validate(*case).status, "ACCEPT")

    def test_mask_and_padding_are_checked_even_for_zero_weights(self):
        for v in (0.000001, 2, False):
            case = consecutive()
            case[1]["ops"][4][2][1] = v
            self.refused(case, "invalid mask")
        case = consecutive(compact=True)
        case[2]["blocks"][0]["slots"][1] = "zero"
        self.assertIsNone(difference(*case[:2]))
        self.refused(case, "nonzero path into ZERO")

    def test_repeated_input_occurrence_and_omission(self):
        case = tiny()
        case[1]["ops"][-1] = ["add", 1, 1]
        self.refused(case, "duplicate feature")
        self.assertIsNotNone(difference(*case[:2]))
        case = tiny()
        case[1]["ops"][-1] = ["mask", 1, [1, 1]]
        self.refused(case, "missing feature")
        case = tiny()
        case[0]["nodes"][0]["weights"] = [[1, 0]]
        self.refused(case, "unexpected feature")
        # Two physical aliases of the same logical input also count twice.
        case = tiny()
        case[0]["input"] = [0, 0]
        self.refused(case, "duplicate feature")

    def test_unconstrained_input_is_not_zero(self):
        case = tiny()
        case[0]["nodes"][0]["weights"] = [[1, 0]]
        case[0]["input"] = [0, "zero"]
        self.assertEqual(validate(*case).status, "ACCEPT")
        case[0]["input"][1] = "any"
        self.assertIsNotNone(difference(*case[:2]))
        self.refused(case, "reads ANY via r2[0] -> r1[0] -> r0[1]")
        case[0]["input"] = ["any", 0]
        self.refused(case, "reads ANY via r2[0] -> r0[0]")

    def test_token_and_known_input_membership(self):
        # All four paths contribute the right feature multiset, but wrong lanes.
        case = consecutive(64, batch=2, compact=True)
        self.assertEqual(validate(*case).status, "ACCEPT")
        case[1]["ops"][0][2] = 33
        self.assertIsNotNone(difference(*case[:2]))
        self.refused(case, "wrong token")
        case = consecutive(64, compact=True)
        case[1]["ops"][0][2] = 5
        self.refused(case, "unexpected feature")

    def test_weighted_path_bindings_survive_role_change(self):
        case = upstream()[WEIGHTED]
        self.assertEqual(validate(*case).status, "ACCEPT")
        bad = deepcopy(case)
        bad[2]["blocks"][1]["tags"][0][0] += 1  # Same numeric weight, different column.
        self.assertIsNone(difference(*bad[:2]))
        self.refused(bad, "expected label")
        bad = deepcopy(case)
        bad[2]["blocks"][1]["tags"] = []
        self.refused(bad, "missing labels")
        bad[2]["blocks"][1]["rule"] = "sum"
        self.refused(bad, "binary source weights")
        case[1]["ops"][9][2][0] = 1
        self.refused(case, "expects 3")

    def test_masked_only_on_the_new_branch(self):
        wrong = branch("unsafe")
        self.refused(wrong, "reads ANY via r24[0]")
        self.assertTrue(validate(*wrong).detail.endswith("r4[1]"))
        inp = [1]+[0]*63
        want = source_maps(wrong[0])
        bad = target_maps(*wrong[:2])
        self.assertEqual(want[0], bad[0])
        self.assertEqual([evaluate(x[1][0], inp) for x in (want, bad)], [1, 4])
        for form in ("strict", "shared", "repair"):
            case = branch(form)
            self.assertEqual(case[0], wrong[0])
            self.assertEqual(validate(*case).status, "ACCEPT")
            self.assertIsNone(difference(*case[:2]))
        repair = branch("repair")
        repair[1]["ops"][11][2][1] = 1
        self.refused(repair, "reads ANY")
        self.assertIsNotNone(difference(*repair[:2]))

    def test_order_origin_and_shared_subgraph(self):
        case = branch("shared")
        case[1]["outputs"].reverse()
        self.refused(case, "output 0")
        case = branch("shared")
        # Reconnect to the input, skipping the declared first SUM.
        case[1]["ops"][11][1] = 0
        self.refused(case, "expected origin r4")
        case = branch("shared")
        case[1]["ops"][11][1] = 12
        self.refused(case, "invalid predecessor")
        case = branch("shared")
        case[0]["outputs"][1]["slots"][1] = "any"
        self.refused(case, "invalid coordinate")

    def test_square_needs_all_consumers(self):
        self.assertEqual(validate(*square(False)).status, "ACCEPT")
        self.assertEqual(validate(*square(True, second=True)).status, "ACCEPT")
        case = square(False, second=True)
        self.assertEqual(difference(*case[:2]), (1, 0, (0, 0), 1, 2))
        self.refused(case, "reads ANY")

    def test_unsupported_and_budget_fail_closed(self):
        case = tiny()
        case[1]["ops"][0][0] = "gather"
        self.refused(case, "unknown operation", "UNKNOWN")
        case = consecutive()
        w = validate(*case).work
        self.assertEqual(validate(*case, budget=w).status, "ACCEPT")
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            VerifiedPlan.from_case(case, budget=w-1)
        # A shared zero subgraph can still have exponentially many paths.
        case = tiny()
        case[0]["nodes"][0]["weights"] = [[0, 0]]
        tape = [["mask", 0, [0, 0]]] + [["add", i, i] for i in range(1, 41)]
        case[1].update(ops=tape, outputs=[len(tape)])
        case[2]["blocks"][0]["end"] = len(tape)
        self.assertEqual(validate(*case, budget=500).status, "UNKNOWN")


class Phase24DataTests(unittest.TestCase):
    def test_full_ideal_audit(self):
        data = audit()
        self.assertEqual(json.loads(json.dumps(data)), load(RESULTS/"audit.json"))
        self.assertEqual(data["summary"]["originals"], {"ACCEPT": 11})
        self.assertEqual(data["summary"]["deletions"], {"ACCEPT": 2, "REJECT": 61})
        self.assertEqual(data["summary"]["bounded"], {"ACCEPT": 306, "REJECT": 1230})

    def test_published_triples_and_replay_without_dependencies(self):
        for name, case in examples().items():
            folder = Path("examples/phase24")/name
            files = [folder/(s+".json") for s in ("source", "program", "witness")]
            self.assertEqual(tuple(map(load, files)), case)
            expected = "REJECT" if name == "unsafe" else "ACCEPT"
            self.assertEqual(replay(*files).status, expected)
            cli = subprocess.run([sys.executable, "-S", "-m", "slotopt.replay", *files],
                                 text=True, capture_output=True)
            self.assertEqual(cli.returncode, int(name == "unsafe"), cli.stderr)
            self.assertEqual(json.loads(cli.stdout)["status"], expected)

    def test_ckks_archive_is_bound_to_checked_snapshots(self):
        from benchmarks.phase24.smoke import experiments
        record = load(RESULTS/"ckks.json")
        count = 0
        for group, (width, cases) in enumerate(experiments()):
            for name, case in cases.items():
                plan = VerifiedPlan.from_case(case)
                rows = [r for r in record["runs"] if r["group"] == group and r["name"] == name]
                self.assertEqual([r["trial"] for r in rows], list(range(record["settings"]["rounds"])))
                for r in rows:
                    self.assertEqual(plan.ids, (r["source"], r["target"], r["witness"]))
                    self.assertEqual(r["width"], width)
                    self.assertEqual(r["steps"], len(plan.graph.ops))
                    self.assertEqual(r["outputs"], list(plan.graph.outputs))
                    self.assertLessEqual(r["max_abs_error"], record["settings"]["tolerance"])
                    count += 1
        self.assertEqual(count, len(record["runs"]))
        self.assertEqual(record["maximum"], max(r["max_abs_error"] for r in record["runs"]))
