"""Check the deposited timing pairs and the two independent CLI traces."""

from collections import Counter
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import unittest

from benchmarks.execution import choose, cost

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "phase19"


def rows(name):
    with (DATA/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ExecutionReport(unittest.TestCase):
    def test_archive(self):
        samples, plans = rows("samples.csv"), rows("plans.csv")
        self.assertEqual(len(plans), 6)
        self.assertEqual(len(samples), 90)
        for blocks in (3, 4):
            cfg = [p for p in plans if int(p["blocks"]) == blocks]
            self.assertEqual(len({p["source"] for p in cfg}), 1)
            self.assertEqual({p["strategy"] for p in cfg}, {"split", "packed", "selected"})
            for p in cfg:
                self.assertEqual((p["n"], p["batch"], p["context_depth"]), ("128", "8", "4"))
                split = p["strategy"] == "split"
                width = int(p["baby"])
                if p["strategy"] == "selected":
                    self.assertEqual(choose(128, blocks), (split, width))
                rotations, _, products = cost(128, blocks, split, width)
                self.assertEqual((int(p["rotations"]), int(p["products"])), (rotations, products))
                self.assertEqual(int(p["masks"]), blocks if split else 0)
                self.assertEqual(p["levels"], "0/1/2/4" if split else "0/1/2/3")
                self.assertLessEqual(float(p["warmup_error"]), 1e-6)
            for pair in range(15):
                batch = [s for s in samples if int(s["blocks"]) == blocks and int(s["pair"]) == pair]
                self.assertEqual({s["strategy"] for s in batch}, {"split", "packed", "selected"})
                self.assertEqual([s["position"] for s in batch], ["0", "1", "2"])
                for s in batch:
                    self.assertEqual(s["level"], "4" if s["strategy"] == "split" else "3")
                    self.assertTrue(0 < float(s["elapsed_ms"]) < float("inf"))
                    self.assertTrue(0 <= float(s["max_abs"]) <= 1e-6)

    def test_traces(self):
        for name in ("hand", "bert"):
            trace = json.loads((DATA/(name+".json")).read_text(encoding="utf-8"))
            steps = trace["steps"]
            self.assertEqual([s["reg"] for s in steps], list(range(len(steps))))
            self.assertEqual([steps[i]["level"] for i in trace["boundaries"]], [0, 1, 2, 3])
            for step in steps:
                self.assertTrue(all(a < step["reg"] for a in step["args"]))
                self.assertTrue(isfinite(step["scale"]) and step["scale"] > 0)
                self.assertEqual(step["scale_degree"], 2)
            if name == "hand":
                base = ROOT / "examples" / "phase18"
                for key in ("source", "program", "witness"):
                    digest = sha256((base/(key+".json")).read_bytes()).hexdigest()
                    self.assertEqual(trace[key+"_sha256"], digest)
                document = json.loads((base/"program.json").read_text(encoding="utf-8"))
                self.assertEqual(trace["outputs"], document["outputs"])
                for step, op in zip(steps[1:], document["ops"], strict=True):
                    self.assertEqual(step["op"], op[0])
                    self.assertEqual(step["args"], op[1:] if op[0] == "add" else [op[1]])
                    self.assertEqual(step["shift"], op[2] if op[0] == "rotate" else 0)
            else:
                plan = next(p for p in rows("plans.csv") if p["strategy"] == "packed"
                            and p["blocks"] == "4")
                for key in ("source", "program", "witness"):
                    self.assertEqual(plan[key], trace[key+"_sha256"])
                self.assertEqual(len(steps)-1, int(plan["instructions"]))
                self.assertEqual(Counter(s["op"] for s in steps)["square"], 1)

    def test_range_failure_retained(self):
        probes = rows("range.csv")
        self.assertEqual(len(probes), 12)
        self.assertEqual(len({p["program"] for p in probes}), 1)
        for p in probes:
            self.assertEqual(int(p["within_tolerance"]), int(float(p["max_abs"]) <= 1e-6))
            if p["depth"] == "3" and float(p["bound"]) == 0.001:
                self.assertGreater(float(p["max_abs"]), 1000)
