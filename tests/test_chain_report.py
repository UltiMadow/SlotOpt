"""Recompute calibration, decisions, paired coverage and regret from the archive."""

import csv
from hashlib import sha256
from pathlib import Path
import random
from statistics import median
import unittest

from benchmarks.chain import POLICIES, band, select
from slotopt.chain import Chain, source_for
from slotopt.chain_search import Infeasible
from slotopt.replay import load


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/phase20"


def records(name):
    with (ARCHIVE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ChainArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exp = load(ARCHIVE / "selection.json")
        cls.profiles = load(ARCHIVE / "calibration.json")
        cls.plans = records("strategies.csv")
        cls.samples = records("samples.csv")

    def test_prices_and_digest(self):
        self.assertEqual(sha256((ARCHIVE / "calibration.json").read_bytes()).hexdigest(),
                         self.exp["profile"])
        for p in self.profiles.values():
            for row, prices in zip(p["samples"], p["prices"], strict=True):
                self.assertEqual({k: round(median(v)) for k, v in row.items()}, prices)
                self.assertTrue(all(len(v) == 11 and min(v) > 0 for v in row.values()))

    def test_synthetic_paths_and_boundaries(self):
        for name in ("small", "long", "band128", "loose128"):
            spec = self.exp["workloads"][name]
            n, batch = (8, 2) if name in ("small", "long") else (128, 8)
            src = source_for(band(n, name == "long"), n, batch)
            profile = self.profiles[str(4*n*batch)]
            chain = Chain(src, profile, widths=spec["widths"], reserve=profile["depth"]-spec["max_level"])
            choices, paths = select(name, chain)
            self.assertEqual(choices, spec["choices"])
            if name == "small":
                self.assertEqual(src, load(ROOT / "examples/phase20/source.json"))
                self.assertEqual(len(paths), 21)
                for row in self.plans:
                    if row["name"] == name:
                        plan = chain.compile(paths[row["path"]])
                        self.assertEqual(plan.ids, (row["source"], row["program"], row["witness"]))

    def test_tightening_key_cap_changes_layout(self):
        src = load(ROOT / "examples/phase20/source.json")
        for cap, expected in enumerate(("periodic", "shift2", "shift4"), start=4):
            chain = Chain(src, self.profiles["64"], widths=(2, 3, 4), reserve=1, key_cap=cap)
            answer = chain.choose()
            self.assertEqual(answer.score, chain.choose("exhaustive").score)
            self.assertEqual(answer.states[1].layout, expected)
            self.assertEqual(len(chain.compile(answer).graph.counts().offsets), cap)
        with self.assertRaises(Infeasible):
            Chain(src, self.profiles["64"], widths=(2, 3, 4), reserve=1, key_cap=3).choose()

    def test_paired_runs_and_measured_regret(self):
        self.assertEqual(set(self.exp["workloads"]),
                         {"small", "long", "band128", "loose128", "bert3", "bert4"})
        for rows in (self.plans, self.samples):
            self.assertEqual({r["name"] for r in rows}, set(self.exp["workloads"]))
        for name, spec in self.exp["workloads"].items():
            rows = [r for r in self.plans if r["name"] == name]
            samples = [r for r in self.samples if r["name"] == name]
            self.assertEqual(len({r["source"] for r in rows}), 1)
            self.assertCountEqual([p for r in rows for p in r["policies"].split()], POLICIES)
            programs = list(dict.fromkeys(r["program"] for r in rows))
            self.assertEqual(len(samples), self.exp["rounds"]*len(programs))
            rng = random.Random(self.exp["order_seed"])
            for pair in range(self.exp["rounds"]):
                order = programs.copy()
                rng.shuffle(order)
                self.assertEqual([(int(s["position"]), s["program"]) for s in samples
                                  if int(s["pair"]) == pair], list(enumerate(order)))
            self.assertTrue(all(0 <= float(s["max_abs"]) <= 1e-6 and
                                int(s["elapsed_ns"]) > 0 for s in samples))
            best = min(float(r["median_ns"]) for r in rows)
            costs = {}
            for r, choice in zip(rows, spec["choices"], strict=True):
                self.assertEqual(choice["path"], r["path"])
                self.assertEqual(choice["policies"], r["policies"].split())
                self.assertEqual(choice["score_ns"], int(r["predicted_ns"]))
                for policy in choice["policies"]:
                    costs[policy] = choice["score_ns"]
                self.assertLessEqual(int(r["level"]), spec["max_level"])
                self.assertTrue(0 <= float(r["warmup_error"]) <= 1e-6)
                value = median(int(s["elapsed_ns"]) for s in samples if s["program"] == r["program"])
                self.assertEqual(value, float(r["median_ns"]))
                self.assertEqual(round(100*(value/best-1), 4), float(r["regret_pct"]))
            self.assertEqual(costs["dp"], costs["exhaustive"])
            self.assertEqual(costs["dp"], min(costs.values()))
