"""Replay frozen graph selections, external evidence and paired measurements."""

import csv
from hashlib import sha256
from pathlib import Path
import random
from statistics import median
import unittest

from benchmarks.dag import select, workloads
from benchmarks.polynomials import difference
from benchmarks.rotom_relayout import REVISION, samples
from benchmarks.skip import prefix_choices
from slotopt.bridge import VerifiedPlan
from slotopt.dag import DAG, calibration
from slotopt.replay import load
from slotopt.validation import validate


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/phase21"
BASE = ROOT / "results/phase20/calibration.json"


def records(filename):
    with filename.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class DagEvidenceTests(unittest.TestCase):
    def test_prices_and_synthetic_predictions(self):
        exp = load(DATA / "selection.json")
        self.assertEqual(exp["calibration"], sha256((DATA / "additions.json").read_bytes()).hexdigest())
        for k, row in load(DATA / "additions.json").items():
            if k == "base":
                continue
            self.assertEqual(len(row["prices"]), 20)
            for key, ns in row["prices"].items():
                self.assertEqual(len(row["samples"][key]), 11)
                self.assertEqual(ns, median(row["samples"][key]))
        for name, source, reserve in workloads():
            spec = exp["workloads"][name]
            profile = calibration(BASE, DATA / "additions.json", len(source["input"]))
            picks, count = select(source, profile, reserve, spec["widths"])
            self.assertEqual(spec["feasible"], count)
            self.assertEqual(reserve, spec["reserve"])
            for k, (d, p) in picks.items():
                choice = spec["choices"][k]
                self.assertEqual((choice["path"], choice["score_ns"]), (p.label(), p.score))
                self.assertEqual(choice["offsets"], sorted(p.offsets))
                self.assertEqual(choice["levels"], list(p.levels))
                if d.n == 8:
                    row = next(r for r in records(DATA / "strategies.csv")
                               if r["name"] == name and r["policy"] == k)
                    verified = d.compile(p)
                    self.assertEqual(verified.ids, (row["source"], row["program"], row["witness"]))
                    self.assertEqual(verified.graph.counts().peak_live, int(row["peak_live"]))
            if name in ("join", "fork"):
                self.assertEqual(load(ROOT / "examples/phase21" / name / "source.json"), source)

    def test_last_only_counterexample(self):
        _, source, reserve = next(t for t in workloads() if t[0] == "skip")
        dag = DAG(source, calibration(BASE, DATA / "additions.json", 64),
                  widths=(2, 3, 4), reserve=reserve)
        winners = prefix_choices(dag)
        exp = load(DATA / "skip/selection.json")
        self.assertEqual({k: v[0] for k, v in winners.items()}, exp["prefix_ns"])
        last_only = min(winners, key=lambda k: winners[k][0])
        self.assertEqual(exp["last_only"], last_only)
        self.assertGreater(winners[last_only][1].score, dag.solve().score)
        for k, (_, plan) in winners.items():
            self.assertEqual(exp["choices"][k]["score_ns"], plan.score)
            self.assertEqual(plan.levels, (0, 1, 2, 3, 3))
            self.assertIsNone(difference(*dag.export(plan)[:2]))

    def test_all_timings(self):
        for root in (DATA, DATA / "skip"):
            exp = load(root / "selection.json")
            rows = records(root / "strategies.csv")
            times = records(root / "samples.csv")
            specs = exp.get("workloads", {"skip": exp})
            self.assertEqual({r["name"] for r in times}, set(specs))
            self.assertEqual({r["name"] for r in rows}, set(specs))
            self.assertEqual(exp["rounds"], 15)
            for name, spec in specs.items():
                group = [r for r in rows if r["name"] == name]
                runs = [t for t in times if t["name"] == name]
                self.assertCountEqual([r["policy"] for r in group], spec["choices"].keys())
                self.assertEqual(len({r["source"] for r in group}), 1)
                ids = list(dict.fromkeys(r["program"] for r in group))
                rng = random.Random(exp["order_seed"])
                self.assertEqual(len(runs), len(ids)*exp["rounds"])
                for i in range(exp["rounds"]):
                    order = ids.copy()
                    rng.shuffle(order)
                    self.assertEqual([(int(t["position"]), t["program"]) for t in runs
                                      if int(t["pair"]) == i], list(enumerate(order)))
                self.assertTrue(all(0 <= float(t["max_abs"]) <= 1e-6 and
                                    int(t["elapsed_ns"]) > 0 for t in runs))
                for row in group:
                    self.assertTrue(0 <= float(row["warmup_error"]) <= 1e-6)
                    self.assertEqual(int(row["predicted_ns"]), spec["choices"][row["policy"]]["score_ns"])
                    self.assertGreater(int(row["rotation_key_bytes"]), 0)
                    self.assertEqual(int(row["median_ns"]), median(int(t["elapsed_ns"])
                                     for t in runs if t["program"] == row["program"]))

    def test_external_case_and_negative_controls(self):
        record = load(DATA / "rotom.json")
        self.assertEqual(record["revision"], REVISION)
        for row, (shape, left, right, kind) in zip(record["cases"], samples(), strict=True):
            self.assertEqual((tuple(row["shape"]), tuple(row["left"]), tuple(row["right"]), row["kind"]),
                             (shape, left, right, kind))
            if kind in ("subtract", "multiple"):
                self.assertEqual(row["status"], "UNSUPPORTED")
                self.assertTrue(row["reason"])
            else:
                self.assertEqual(row["status"], "ACCEPT")
        root = ROOT / "examples/phase21/rotom"
        case = [load(root / f"{name}.json") for name in ("source", "program", "witness")]
        plan = VerifiedPlan.from_case(case)
        self.assertEqual(next(r["program"] for r in record["cases"] if r["kind"] == "prepacked"),
                         plan.program_id)
        self.assertIsNone(difference(*case[:2]))
        src, target, proof = case
        self.assertEqual(validate(src | dict(input=list(range(8))), target, proof).status, "REJECT")
        src["nodes"][0]["weights"][0][0] = 2
        self.assertEqual(validate(*case).status, "REJECT")
