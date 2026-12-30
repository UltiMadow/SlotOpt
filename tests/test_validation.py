"""Positive, adversarial and differential checks for compositional validation."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from benchmarks.polynomials import difference, evaluate, source_maps, target_maps
from benchmarks.validation import audit_cases, hand, mutations
from examples.validation_cases import fixture, single, write_case
from slotopt.replay import replay
from slotopt.validation import validate


def padded():
    # y=3x, one required-zero output and two unconstrained input slots.
    source = dict(version=1, batch=1, features=1, input=[0, "any", "zero", "any"],
                  nodes=[dict(op="linear", args=[0], weights=[[3]])],
                  outputs=[dict(node=1, slots=[0, "zero", "zero", "zero"])])
    target = dict(version=1, width=4, ops=[["mul", 0, [3, 3, 3, 0]],
                                          ["mask", 1, [1, 0, 1, 1]]], outputs=[2])
    proof = dict(version=1, blocks=[dict(end=2, slots=source["outputs"][0]["slots"].copy(),
                                         tags=[[1, 1, 1, 0]])])
    return source, target, proof


class CompositionalTests(unittest.TestCase):
    def rejected(self, case, reason):
        verdict = validate(*case)
        self.assertEqual(verdict.status, "REJECT", verdict)
        self.assertIn(reason, verdict.detail)

    def test_hand_example_all_slots(self):
        case = hand()
        self.assertEqual(validate(*case).status, "ACCEPT")
        expected = {(0, 0): 5, (0, 1): -2, (1, 1): 5}
        for maps in (source_maps(case[0]), target_maps(*case[:2])):
            self.assertEqual(maps, [[expected]*4])
            self.assertEqual(evaluate(maps[0][0], [2, 1]), 21)

    def test_reference_sign_hidden_by_square(self):
        case = dict(mutations())["unobservable-sign"]
        self.assertIsNone(difference(*case[:2]))
        self.rejected(case, "label 4")
        # Even fixing the label on the changed coefficient cannot establish
        # that the path reads the correct column of the row.
        case[2]["blocks"][0]["tags"] = [[1, 3, 1, 3], [2, 4, 2, 4]]
        self.rejected(case, "expected label")

    def test_partial_sums_wrong_only_on_mixed_input(self):
        src, target, proof = hand()
        # h=a+b in every slot, z=h^2. Mutate the target to square first.
        src["nodes"] = [dict(op="linear", args=[0], weights=[[1, 1]]), src["nodes"][1]]
        src["outputs"][0]["node"] = 2
        target["ops"] = [["square", 0], ["rotate", 1, 1], ["add", 1, 2]]
        target["outputs"] = [3]
        proof["blocks"] = [dict(end=j, slots=[0]*4, tags=[]) for j in (2, 3)]
        a = source_maps(src)[0][0]
        b = target_maps(src, target)[0][0]
        for x in ([1, 0], [0, 1]):
            self.assertEqual(evaluate(a, x), evaluate(b, x))
        self.assertEqual((evaluate(a, [1, 1]), evaluate(b, [1, 1])), (4, 2))
        self.rejected((src, target, proof), "square inside linear")

    def test_fixed_zero_padding_any_and_mask(self):
        case = padded()
        self.assertEqual(validate(*case).status, "ACCEPT")
        self.assertIsNone(difference(*case[:2]))
        case[1]["ops"][1][2][1] = 1
        self.rejected(case, "reads ANY")
        self.assertEqual(difference(*case[:2])[:2], (0, 1))
        case[0]["input"][1] = 0
        self.rejected(case, "nonzero path into ZERO")
        case[1]["ops"][1][2][1] = 0.001
        self.rejected(case, "invalid mask")

    def test_inactive_constants_are_checked(self):
        case = padded()
        case[1]["ops"][0][2][1] = 999
        self.assertIsNone(difference(*case[:2]))
        self.rejected(case, "expects 3, got 999")

    def test_duplicate_and_missing_columns(self):
        src, program, witness = hand()
        program["ops"][3] = ["add", 2, 2]
        self.rejected((src, program, witness), "duplicate feature")
        program["ops"][3] = ["add", 2, 3]
        program["ops"][2][2][0] = 0
        witness["blocks"][0]["tags"][1][0] = 0
        self.rejected((src, program, witness), "missing feature 1")

    def test_equal_coefficients_still_check_provenance(self):
        case = hand()
        case[2]["blocks"][0]["tags"][0][0] = 2
        self.rejected(case, "expected label 1, got 2")

    def test_token_and_shift(self):
        case = single(np.ones((2, 2), dtype=int), batch=2, baby=2)
        rotate = next(op for op in case[1]["ops"] if op[0] == "rotate")
        rotate[2] = 1
        self.rejected(case, "wrong token")
        self.assertIsNotNone(difference(*case[:2]))

    def test_boundaries_residual_and_fork(self):
        case = fixture(residual=True, fork=True)
        self.assertEqual(validate(*case).status, "ACCEPT")
        for index in (-2, -1):
            bad = deepcopy(case)
            bad[1]["ops"][index][1] = 1
            self.rejected(bad, "expected")
            self.assertIsNotNone(difference(*bad[:2]))
        case[1]["outputs"].reverse()
        self.rejected(case, "output 0")
        self.assertIsNotNone(difference(*case[:2]))

    def test_cross_cut_and_unclaimed_instructions(self):
        case = hand()
        case[1]["ops"][5][1] = 2
        self.rejected(case, "undeclared")
        case = hand()
        case[2]["blocks"][0]["end"] = 3
        self.rejected(case, "missing feature")
        case = hand()
        case[1]["ops"].append(["add", 0, 0])
        self.rejected(case, "unclaimed")
        case = hand()
        case[1]["ops"][6:7] = [["rotate", 6, 2], ["rotate", 6, 1]]
        case[1]["ops"][-1][-1] = 8
        case[1]["outputs"] = [9]
        case[2]["blocks"][-1]["end"] = 9
        self.rejected(case, "unused register r7")

    def test_output_and_copy_coverage(self):
        case = hand()
        case[2]["blocks"][0]["slots"][2] = 1
        self.rejected(case, "expected label")
        case = hand()
        case[2]["blocks"][1]["slots"][1] = 0
        self.rejected(case, "square cannot use")
        case = hand()
        case[0]["outputs"][0]["slots"][3] = "any"
        self.rejected(case, "invalid coordinate")
        case = hand()
        case[0]["outputs"][0]["slots"] = ["zero"]*4
        self.rejected(case, "incomplete public output")
        case = hand()
        case[2]["blocks"][-1]["slots"][0] = "any"
        self.rejected(case, "output 0, slot 0")

    def test_nonfinite_and_types(self):
        for value in (None, True, "1", float("inf"), float("nan")):
            case = hand()
            case[1]["ops"][1][2][0] = value
            self.rejected(case, "expects")
        for value in (False, -1, 1.0, [], {}):
            case = hand()
            case[1]["ops"][0][1] = value
            self.rejected(case, "edge")
        case = hand()
        case[2]["blocks"][0]["accept"] = True
        self.rejected(case, "expected fields")

    def test_exact_float_binding_and_zero(self):
        case = single(np.array([[0.0, 1e-300], [-0.25, 1.0]]), 1, 2)
        self.assertEqual(validate(*case).status, "ACCEPT")
        self.assertIsNone(difference(*case[:2]))
        ins = next(x for x in case[1]["ops"] if x[0] == "mul" and 1e-300 in x[2])
        ins[2][ins[2].index(1e-300)] = 0
        self.rejected(case, "expects")
        self.assertIsNotNone(difference(*case[:2]))

    def test_budget_and_unsupported(self):
        case = hand()
        work = validate(*case).work
        self.assertEqual(validate(*case, budget=work-1).status, "UNKNOWN")
        self.assertEqual(validate(*case, budget=work).status, "ACCEPT")
        case[1]["ops"][0][0] = "permute"
        self.assertEqual(validate(*case).status, "UNKNOWN")
        case = padded()
        case[1]["ops"][1] = ["mul", 1, [3]*4]
        case[2]["blocks"][0]["tags"].append([1]*4)
        self.assertEqual(validate(*case).status, "UNKNOWN")

    def test_alias_and_token_mutations_with_consistent_labels(self):
        # Both numerical and label runs use the same defective column formula.
        for blocks in (3, 4):
            case = fixture(blocks=blocks, omit_carry=True)
            self.assertIsNotNone(difference(*case[:2]))
            self.rejected(case, "expected label")
        broken = fixture(residual=True, fork=True, omit_carry=True)
        x = [1, 0, 0, 0, 0, 0]
        want = evaluate(source_maps(broken[0])[0][2], x)
        got = evaluate(target_maps(*broken[:2])[0][2], x)
        self.assertEqual((want, got), (-42894, -40743))
        case = fixture(blocks=3)
        # Both adjacent positions are equal in shape but represent different tokens.
        start = case[2]["blocks"][1]["end"]
        rotate = next(ins for ins in case[1]["ops"][start:] if ins[0] == "rotate")
        rotate[2] += 1
        self.rejected(case, "wrong token")

    def test_semantics_preserving_rewrites(self):
        case = hand()
        # Commute a sum within a linear block. The checker follows both real paths.
        case[1]["ops"][3] = ["add", 3, 2]
        self.assertIsNone(difference(*case[:2]))
        self.assertEqual(validate(*case).status, "ACCEPT")
        # A weight can be changed in both trusted and emitted data if its
        # labelled paths are still correct for that new source instance.
        case[0]["nodes"][0]["weights"][1][1] = 7
        case[1]["ops"][1][2] = [1, 7, 1, 7]
        self.assertIsNone(difference(*case[:2]))
        self.assertEqual(validate(*case).status, "ACCEPT")

    def test_incomplete_cut_cannot_hide_a_live_read(self):
        case = fixture(blocks=3)
        case[2]["blocks"][0]["slots"][0] = "any"
        case[2]["blocks"][1]["slots"][0] = "any"
        self.rejected(case, "reads ANY")
        # Repeating a result or requesting a different output layout must
        # also agree with the trusted *ordered* output list.
        case = fixture(residual=True, fork=True)
        case[1]["outputs"][1] = case[1]["outputs"][0]
        self.rejected(case, "output 1")

    def test_all_zero_row_and_input_copies(self):
        case = single(np.array([[0, 0], [1, 1]]), 1, 2)
        self.assertEqual(validate(*case).status, "ACCEPT")
        case[0]["input"][2] = 1
        self.assertIsNotNone(difference(*case[:2]))
        self.rejected(case, "expected label")

    def test_cli_exit_codes_and_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_case(Path(tmp) / "case", hand())
            # Disable site-packages. JSON replay has no optimizer or NumPy dependency.
            cmd = [sys.executable, "-S", "-m", "slotopt.replay", *paths]
            for extra, expected, code in (([], "ACCEPT", 0), (["--budget", "1"], "UNKNOWN", 2),
                                           ([], "REJECT", 1)):
                if code == 1:
                    paths[1].write_text('{"version":1,"version":1}', encoding="utf-8")
                result = subprocess.run(cmd+extra, capture_output=True, text=True)
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], expected)
            self.assertIn("duplicate JSON", replay(*paths).detail)

    def test_exact_corpus(self):
        rows = audit_cases()
        path = Path(__file__).resolve().parents[1] / "results" / "phase18" / "cases.csv"
        with path.open(encoding="utf-8", newline="") as f:
            expected = list(csv.DictReader(f))
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in rows], expected)
        self.assertEqual(sum(r["group"] == "original" for r in rows), 104)
        self.assertEqual(sum(r["semantic"] == "different" for r in rows), 172)
        equal_rejects = [r["case"] for r in rows if r["semantic"] == "equal"
                         and r["status"] == "REJECT"]
        self.assertEqual(sum("-node" in key for key in equal_rejects), 17)
        self.assertEqual(sum("-weight" in key for key in equal_rejects), 18)
        self.assertIn("unobservable-sign", equal_rejects)
        self.assertFalse(any(r["status"] == "UNKNOWN" for r in rows))
