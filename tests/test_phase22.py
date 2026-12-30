"""Functional, protocol and artifact checks for the evaluation."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.phase22.audit import audit_local
from benchmarks.phase22.design import CONFIG, check_inputs, copies
from benchmarks.phase22.freeze import selection
from benchmarks.phase22.figure import render
from benchmarks.phase22.reproduce import check_archive, equivalent
from benchmarks.phase22.scaling import chain
from benchmarks.polynomials import difference
from slotopt.copies import export_copies
from slotopt.replay import load, replay
from slotopt.validation import validate


DATA = Path("results/phase22")


class DemandTests(unittest.TestCase):
    def test_missing_consumer_is_observable(self):
        case = [Path("examples/phase22")/f"{k}.json" for k in ("source", "program", "witness")]
        verdict = replay(*case)
        self.assertEqual(verdict.status, "REJECT")
        self.assertIn("reads ANY", verdict.detail)
        self.assertEqual(difference(*map(load, case[:2]))[:2], (1, 0))

    def test_join_reinstates_strict_contract(self):
        w, both = copies(8, 2)
        a = export_copies(w, both, 2, 2)
        b = export_copies(w, both, 2, 2, relax=True)
        self.assertEqual(a, b)
        for u, live in zip(both, ({0, 2}, {1, 3}), strict=True):
            triple = export_copies(w, [u], 2, 2, relax=True)
            self.assertEqual(validate(*triple).status, "ACCEPT")
            self.assertIsNone(difference(*triple[:2]))
            slots = triple[2]["blocks"][0]["slots"]
            self.assertEqual({i//16 for i, s in enumerate(slots) if s != "any"}, live)
            self.assertEqual({s for s in slots if s != "any"}, set(range(16)))

    def test_nonuniform_demand_and_empty_reads(self):
        rng = np.random.default_rng(9292)
        for _ in range(5):
            a, b = rng.integers(-3, 4, (2, 8, 8))
            b *= rng.random((8, 8)) < .15
            for layout in ("periodic", "shift2", "shift4"):
                case = export_copies(a, [b], 2, 2, layout, relax=True)
                self.assertEqual(validate(*case).status, "ACCEPT")
                self.assertIsNone(difference(*case[:2]))
        case = export_copies(a, [np.zeros_like(a)], 1, 2, relax=True)
        self.assertEqual(validate(*case).status, "ACCEPT")
        self.assertIsNone(difference(*case[:2]))
        with self.assertRaises(ValueError):
            export_copies(a, [], 2, 2)

    def test_scaling_input_has_exact_semantics(self):
        for squares in (1, 2):
            example = chain(4, squares)
            self.assertEqual(validate(*example).status, "ACCEPT")
            self.assertIsNone(difference(*example[:2]))


class ArchiveTests(unittest.TestCase):
    def test_plot_replays_and_second_scaling_run_is_complete(self):
        self.assertEqual(render(DATA), (DATA / "paired.svg").read_text(encoding="utf-8"))
        def keys(path):
            return [(r["n"], r["squares"], r["method"], r["status"])
                    for r in load(path / "scaling.json")]
        self.assertEqual(keys(DATA), keys(DATA / "repeat"))

    def test_recompute_tables_and_all_small_decisions(self):
        check_inputs()
        baseline = check_archive(DATA)
        repeat = check_archive(DATA / "repeat")
        with tempfile.TemporaryDirectory() as tmp:
            for name, rows in baseline.items():
                equivalent(repeat[name], rows)
                if next(iter(rows.values()))["slots"] == 64:
                    equivalent(selection(Path(tmp), name), rows)
            self.assertEqual(list(audit_local(Path(tmp))), load(DATA / "local.json"))

    def test_oracle_coverage(self):
        scales = load(DATA / "scaling.json")
        spec = CONFIG["scaling"]
        expected = [(n, s, method) for n in spec["widths"] for s in spec["squares"]
                    for method in ("blocks", "exact")]
        self.assertCountEqual([(r["n"], r["squares"], r["method"]) for r in scales], expected)
        for r in scales:
            self.assertGreater(r["peak_kib"], 0)
            if r["status"] in ("ACCEPT", "EQUAL"):
                self.assertEqual(len(r["times_ns"]), spec["repeats"])
            else:
                self.assertIn(r["status"], ("UNKNOWN", "TIMEOUT", "MEMORY"))
            self.assertTrue(all(t > 0 for t in r["times_ns"]))
        mutations = load(DATA / "local.json")+load(DATA / "external.json")
        self.assertFalse(any(r["status"] == "ACCEPT" and r["semantic"] != "equal"
                             for r in mutations))
        counts = Counter((r["semantic"], r["status"]) for r in mutations)
        self.assertEqual(counts, {("different", "REJECT"): 154, ("equal", "ACCEPT"): 81,
                                  ("equal", "REJECT"): 11, ("unassessed", "UNSUPPORTED"): 2})

    def test_external_ids_and_single_changes(self):
        data = load(DATA / "external.json")
        previous = load(Path("results/phase21/rotom.json"))
        self.assertEqual(CONFIG["rotom"], previous["revision"])
        for i, row in enumerate(previous["cases"]):
            group = [r for r in data if r["group"] == f"rotom-{i}"]
            if row["status"] == "UNSUPPORTED":
                self.assertEqual([r["status"] for r in group], ["UNSUPPORTED"])
            else:
                self.assertEqual(group[0]["program"], row["program"])
                self.assertEqual([r["edit"] for r in group], ["original", "drop-mask-bit"])
                self.assertEqual(group[1]["semantic"], "different")
