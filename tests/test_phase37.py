"""Regression tests for the archived study. No Lean, Rotom or OpenFHE installation required."""
from collections import Counter
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from benchmarks.audit import audit as audit_replay
from benchmarks.phase37.audit import stress_oracle, truth, verify
from benchmarks.phase37.blind import variants
from benchmarks.phase37.design import ROOT, SPEC, controlled, frame
from benchmarks.phase37.run import audit, seal


HELD = ROOT / "held"


def rows(name, directory=HELD / "audit"):
    with (directory / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


class HeldStudy(unittest.TestCase):
    def test_seals_and_predeclared_inputs(self):
        for split in ("dev", "held"):
            folder = ROOT / split
            self.assertEqual(json.loads((folder / "seal.json").read_text()), seal(split, folder))
            data = json.loads((folder / "cases.json").read_text())
            self.assertEqual([(r["group"], r["family"], r["n"], r["depth"]) for r in data],
                             list(frame(split)))
        self.assertEqual(len(data), 29)
        self.assertEqual(len({r["key"] for r in data}), 29)
        self.assertEqual((HELD / "axioms.txt").read_text().splitlines(), [
            f"'SlotOpt.Squares.{name}' depends on axioms: [propext, Quot.sound]"
            for name in ("sound", "fallback_sound")
        ])

    def test_rebuild_tables(self):
        data = json.loads((HELD / "cases.json").read_text())
        decisions = [json.loads(line) for line in (HELD / "decisions.jsonl").read_text().splitlines()]
        self.assertEqual(len(decisions), 810)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            verify(data, decisions, out)
            for name in ("coverage.csv", "changes.csv", "profiles.csv", "overlap.csv"):
                self.assertEqual((out / name).read_bytes(), (HELD / "audit" / name).read_bytes())

    def test_detect_change_before_replay(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(ROOT / "dev", Path(tmp) / "dev")
            with (folder / "cases.json").open("a") as f:
                f.write(" ")
            with self.assertRaisesRegex(ValueError, "archive changed"):
                audit("dev", folder, Path(tmp) / "tables", False)

    def test_trial_integrity(self):
        folder = ROOT / "dev"
        data = json.loads((folder / "cases.json").read_text())
        runs = [json.loads(line) for line in (folder / "decisions.jsonl").read_text().splitlines()]
        with TemporaryDirectory() as tmp:
            for changed, error in ((runs + runs[:1], "duplicate trial"),
                                   (runs[1:], "missing trial"),
                                   ([dict(runs[0], inputs="wrong")] + runs[1:], "different input")):
                with self.assertRaisesRegex(ValueError, error):
                    verify(data, changed, Path(tmp))
            with self.assertRaisesRegex(ValueError, "wrong acceptance"):
                verify(data, [dict(r, status="accept") if r["variant"] == "edit" else r
                              for r in runs], Path(tmp))

    def test_large_power_without_word_expansion(self):
        s, t = controlled(8, 6)
        item = dict(group="stress", n=8, depth=6)
        self.assertEqual(stress_oracle(t), [(frozenset(range(8)), 64, 1)] * 8)
        v = dict(variants(s, t))
        self.assertFalse(truth(item, s, v["original"]))
        self.assertFalse(truth(item, s, v["swap"]))
        self.assertEqual(truth(item, s, v["edit"]), "unit input 0: expected 1, got 4294967296")
        t["ops"][2][-1] = 1  # second reduction overlaps the first
        with self.assertRaisesRegex(ValueError, "outside independent"):
            stress_oracle(t)

    def test_separate_scope_and_coverage(self):
        cases = rows("coverage")
        self.assertEqual(Counter(r["status"] for r in cases), {"imported": 27, "unsupported": 2})
        self.assertEqual([sum(r[m] == "accept" for r in cases) for m in SPEC["methods"]],
                         [1, 26, 26, 21, 26, 27])
        stress = [r for r in cases if r["group"] == "stress"]
        self.assertEqual(Counter(r["full"] for r in stress), {"accept": 6, "resource": 6})
        self.assertTrue(all(r["local"] == r["fallback"] == "accept" for r in stress))
        control, = [r for r in cases if r["group"] == "control"]
        self.assertEqual((control["full"], control["local"], control["fallback"]),
                         ("accept", "unequalForms", "accept"))

    def test_overlap_by_structure_and_interface(self):
        data = [r for r in rows("overlap") if r["group"] == "tensor"]
        self.assertEqual(len(data), 12)
        for name, count in (("topology", 4), ("logical", 12), ("physical", 12)):
            self.assertEqual(len({r[name] for r in data}), count)
            self.assertTrue(all(r[name + "_seen"] == "False" for r in data))
        self.assertTrue(all(r["interface_seen"] == "True" for r in data))

    def test_execution_is_limited_to_replayed_cases(self):
        data = rows("ckks")
        self.assertEqual(len(data), 78)
        self.assertEqual(Counter(r["key"] for r in data),
                         {r["key"]: 3 for r in rows("coverage") if r["auto"] == "accept"})
        self.assertTrue(all(r["status"] == "ok" and float(r["max_abs"]) <= 1e-6 for r in data))

    def test_clean_repeat_agrees_except_measurements(self):
        for name, varying in (("ckks", {"max_abs"}),
                              ("profiles", {"ns", "prep_ns", "replay_ns", "wall_ns", "max_kib"})):
            repeat = rows(name, ROOT / "repeat")
            for first, second in zip(rows(name), repeat, strict=True):
                self.assertEqual(first.keys(), second.keys())
                for key in first.keys() - varying:
                    self.assertEqual(first[key], second[key])
                if name == "ckks":
                    self.assertLessEqual(float(second["max_abs"]), 1e-6)

    def test_shared_metadata_rejects_tampering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "phase5").mkdir()
            for path, error in (("phase5/bert.json", "metadata changed"),
                                ("../bert.json", "invalid metadata path")):
                (root / "shared-metadata.json").write_text(json.dumps({path: "changed"}))
                with self.assertRaisesRegex(ValueError, error):
                    audit_replay(root, root / "tables")
