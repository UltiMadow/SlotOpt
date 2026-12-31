"""Adversarial boundary replay tests, independent of the Lean build."""
from copy import deepcopy
import csv
from pathlib import Path
import unittest

from benchmarks.phase30.design import corpus
from benchmarks.phase30.online import smoke_cases
from benchmarks.phase31.study import challenges, mutations
from slotopt.absorption.evidence import Meter, audit, boundary, compare, replay, snapshot
from slotopt.contextual import digest
from slotopt.replay import load

SRC = corpus()["twins-dense-8-1"]
SID = digest(SRC)
BASE,LEFT,RIGHT,BOTH = [t for edit,t in smoke_cases(SRC)]
ARCHIVE = Path("results/phase31/audit")


class ReceiptTests(unittest.TestCase):
    def test_equivalence(self):
        for t in (LEFT,RIGHT,BOTH):
            record = compare(BASE,t,[2,3],expected_source=SID)
            a,b = (record[k]["blocks"] for k in ("before","after"))
            self.assertEqual([v["logical"] for v in a],[v["logical"] for v in b])
            self.assertNotEqual([v["physical"] for v in a],[v["physical"] for v in b])
            self.assertEqual([v["paths"] for v in b],[256,256])
            self.assertEqual(replay(BASE,t,[2,3],record,expected_source=SID),record)

    def test_stale_sibling(self):
        r = compare(BASE,LEFT,[2],expected_source=SID)
        with self.assertRaisesRegex(ValueError,"stale"):
            replay(BASE,BOTH,[2],r,expected_source=SID)

    def test_reject_tampered_trace(self):
        r = compare(BASE,BOTH,[2],expected_source=SID)
        for field,value in (("version",True),("untrusted",0),("nodes",[3])):
            with self.assertRaisesRegex(ValueError,"altered"):
                replay(BASE,BOTH,[2],r|{field:value},expected_source=SID)
        r["after"]["blocks"][0]["paths"] -= 1
        with self.assertRaisesRegex(ValueError,"altered"):
            replay(BASE,BOTH,[2],r,expected_source=SID)

    def test_callers_own_the_source(self):
        for k in ("",None,"bad"):
            with self.assertRaises(ValueError):
                audit(BASE,[2],expected_source=k)

    def test_budgets(self):
        for opts in (dict(trace_budget=1),dict(budget=1)):
            with self.assertRaisesRegex(ValueError,"UNKNOWN"):
                audit(BOTH,[2],expected_source=SID,**opts)

    def test_invalid_boundaries(self):
        for nodes in ([],[2,2],[1],[0],[True],[4]):
            with self.assertRaises(ValueError):
                audit(BASE,nodes,expected_source=SID)

    def test_verdicts(self):
        rows = challenges()
        self.assertEqual(rows,load(ARCHIVE/"mutations.json"))
        self.assertEqual(sum(r["status"]=="REJECT" for r in rows),9)
        for name,case,kind in mutations():
            if kind!="same":
                with self.assertRaises(ValueError,msg=name):
                    audit(case,[1],expected_source=digest(case[0]))
            elif name=="padding":
                logical,_ = audit(case,[1],expected_source=digest(case[0]))
                self.assertEqual(logical[0][-1],("zero",()))

    def test_forward_pass_independently_rejects_wrong_tag(self):
        plan,src,proof = snapshot(BOTH,SID,60000000)
        invalid = deepcopy(proof)
        for row in invalid["blocks"][1]["tags"]:
            row[:] = [0]*len(row)
        with self.assertRaisesRegex(ValueError,"incorrect origin"):
            boundary(plan,src,invalid,2,Meter(100000))

    def test_forward_pass_independently_rejects_wrong_copy(self):
        plan,src,proof = snapshot(BOTH,SID,60000000)
        proof["blocks"][0]["slots"] = [0]*32
        with self.assertRaisesRegex(ValueError,"incorrect origin"):
            boundary(plan,src,proof,2,Meter(100000))

    def test_no_stale_reuse(self):
        r = compare(BASE,LEFT,[2],expected_source=SID)
        bad = deepcopy(LEFT)
        bad[2]["blocks"][1]["tags"][0][0] = -1
        with self.assertRaises(ValueError):
            replay(BASE,bad,[2],r,expected_source=SID)
        replay(BASE,LEFT,[2],r,expected_source=SID)

    def test_inventory(self):
        with (ARCHIVE/"origins.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows),36)
        self.assertEqual(sum(int(r["programs"]) for r in rows),756)
        self.assertEqual(sum(int(r["edges"]) for r in rows),920)
