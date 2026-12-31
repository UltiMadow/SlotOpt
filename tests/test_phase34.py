import csv
from pathlib import Path
import unittest

import numpy as np

from benchmarks.phase34.audit import audit
from benchmarks.phase34.heir import check
from examples.check_shared import example


ROOT = Path("results/phase34")


class CaptureTests(unittest.TestCase):
    def test_frame(self):
        rows = list(audit(ROOT/"rotom.jsonl"))
        with (ROOT/"coverage.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)),[{k:str(v) for k,v in r.items()} for r in rows])
        self.assertEqual(len(rows),32)
        self.assertEqual(sum(r["off_after"]=="exact" for r in rows),20)
        self.assertFalse(any(r["on_absent"] or r["off_absent"] for r in rows))

    def test_two_sources(self):
        x = np.zeros((4,4),dtype=int)
        x[0,1]=1
        a,b = x.sum(0),x.sum(1)
        self.assertEqual((a+b).tolist(),[1,1,0,0])
        self.assertEqual((a+a).tolist(),[0,2,0,0])
        d = ROOT/"heir"
        for w in (16,4096):
            join = (d/f"join-{w}.mlir").read_text()
            self.assertEqual(join,(d/f"columns-{w}.mlir").read_text())
            self.assertEqual(len(check(join)),5)
            self.assertIn("tensor_ext.remap ",(d/f"join-{w}-stages.txt").read_text())
            self.assertNotIn("tensor_ext.remap ",(d/f"columns-{w}-stages.txt").read_text())
            with self.assertRaises(ValueError):
                check(join.replace("%ct_2, %ct_2","%ct_2, %ct"))

    def test_wrong_rotation(self):
        plan,delta = example()
        self.assertEqual(plan.graph.outputs,(125,86,124))
        self.assertEqual(delta,(0,9,(9,),2,1))
