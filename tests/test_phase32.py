"""Flat Rotom recovery without oracle access, warm-prefix invalidation and costing."""
from collections import Counter
from copy import deepcopy
import csv
import unittest

from benchmarks.phase32.design import ROOT,SPEC,designs
from benchmarks.phase32.pilot import design,rows
from benchmarks.phase32.study import flat_cases,perturb
from benchmarks.polynomials import difference
from slotopt.absorption.evidence import audit
from slotopt.contextual import digest
from slotopt.relayout import Prefixes, propose, recover
from slotopt.replay import load

CASES = list(flat_cases())
NAME,SRC,TARGET = CASES[0]
SID = digest(SRC)
REF = load(ROOT/"capture/oracle.json")


class RelayoutTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(CASES),310)
        self.assertEqual(len(dict(designs())),310)
        self.assertEqual(len({digest(s) for _,s,t in CASES}),100)
        self.assertEqual(len({digest(t) for _,s,t in CASES}),110)
        self.assertEqual(len({(digest(s),digest(t)) for _,s,t in CASES}),310)
        controls = load(ROOT/"capture/controls.json")["controls"]
        self.assertEqual(sum("program" in v for v in controls),37)
        self.assertEqual(sum("reason" in v for v in controls),2)

    def test_recovery(self):
        for name,s,t in CASES:
            p,triple = recover(s,t,expected_source=digest(s))
            self.assertEqual(triple[2]["blocks"][0],REF[name]|dict(tags=[]))
            self.assertEqual(p.graph.outputs,tuple(t["outputs"]))
            self.assertIsNone(difference(s,t))

    def test_evidence_binding(self):
        p,t = recover(SRC,TARGET,expected_source=SID)
        _,info = audit(t,[1,2,3],expected_source=SID)
        self.assertEqual([b["paths"] for b in info["blocks"]],[8]*3)
        with self.assertRaises(ValueError):
            recover(SRC,TARGET,expected_source="wrong")
        self.assertEqual(info["ids"],list(p.ids))

    def test_shifted_pack(self):
        _,s,t = CASES[1]
        self.assertNotEqual(s["input"],SRC["input"])
        pp = propose(s,t)
        self.assertEqual(pp["blocks"][0]["slots"],propose(SRC,TARGET)["blocks"][0]["slots"])
        self.assertNotEqual(pp["blocks"][0]["end"],propose(SRC,TARGET)["blocks"][0]["end"])

    def test_cache_reuse(self):
        c = Prefixes(2)
        a = propose(SRC,TARGET,cache=c)
        a["blocks"][0]["slots"].reverse()
        _,s,t = CASES[2]
        p,triple = recover(s,t,expected_source=digest(s),cache=c)
        self.assertEqual((c.hits,c.misses),(1,1))
        self.assertEqual(triple[2]["blocks"][0],REF[NAME]|dict(tags=[]))
        self.assertNotEqual(p.program_id,digest(TARGET))

    def test_cache_eviction(self):
        c = Prefixes(1)
        for _,s,t in [CASES[0],CASES[1],CASES[0]]:
            propose(s,t,cache=c)
        self.assertEqual((c.hits,c.misses),(0,3))
        with self.assertRaises(ValueError):
            Prefixes(0)

    def test_changed_input_contract(self):
        c = Prefixes()
        propose(SRC,TARGET,cache=c)
        other = deepcopy(SRC)
        other["input"].reverse()
        with self.assertRaises(ValueError):
            recover(other,TARGET,expected_source=digest(other),cache=c)
        self.assertEqual(c.misses,2)

    def test_cache_cannot_grant_execution(self):
        c = Prefixes()
        propose(SRC,TARGET,cache=c)
        key = next(iter(c._layouts))
        c._layouts[key] = tuple(reversed(c._layouts[key]))
        with self.assertRaises(ValueError):
            recover(SRC,TARGET,expected_source=SID,cache=c)
        self.assertEqual(c.hits,1)

    def test_changed_suffix(self):
        c = Prefixes()
        propose(SRC,TARGET,cache=c)
        bad = deepcopy(TARGET)
        last = next(op for op in reversed(bad["ops"]) if op[0]=="rotate")
        last[2] = last[2]%7+1
        with self.assertRaises(ValueError):
            recover(SRC,bad,expected_source=SID,cache=c)
        self.assertEqual(c.hits,1)

    def test_changed_prefix(self):
        c = Prefixes()
        propose(SRC,TARGET,cache=c)
        bad = deepcopy(TARGET)
        bad["ops"][0][2][0] = 0
        with self.assertRaises(ValueError):
            recover(SRC,bad,expected_source=SID,cache=c)
        self.assertEqual(c.misses,2)

    def test_mutations(self):
        _,triple = recover(SRC,TARGET,expected_source=SID)
        for kind,t in perturb(triple):
            if kind=="commute":
                recover(SRC,t,expected_source=SID)
            else:
                with self.assertRaises(ValueError,msg=kind):
                    recover(SRC,t,expected_source=SID)

    def test_unsupported(self):
        for ins in (["rotate",0,8],["square",0],["mul",0,[1]*8],["add",0,1],
                    ["mask",0,[True]*8],["rotate",False,1]):
            t = deepcopy(TARGET)
            t["ops"][0] = ins
            with self.assertRaises(ValueError):
                recover(SRC,t,expected_source=SID)

    def test_no_silent_limits(self):
        for budget in (0,1,False,200):
            with self.assertRaises(ValueError):
                recover(SRC,TARGET,expected_source=SID,budget=budget)
        a = deepcopy(SRC)
        a["nodes"][0]["weights"][0][0] = 2
        with self.assertRaises(ValueError):
            recover(a,TARGET,expected_source=digest(a))

    def test_recorded_edits(self):
        with (ROOT/"checked/mutations.csv").open() as f:
            counts = Counter((r["changed"],r["status"]) for r in csv.DictReader(f))
        self.assertEqual(counts,{("True","REJECT"):1240,("False","ACCEPT"):310,
                                 ("False","REJECT"):310})

    def test_encrypted_archive(self):
        errors = load(ROOT/"ckks.json")["errors"]
        self.assertEqual(list(errors),[name for name,_,_ in CASES])
        self.assertEqual(sum(map(len,errors.values())),318)
        self.assertLess(max(map(max,errors.values())),SPEC["tolerance"])


class PilotTests(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(design(),load(ROOT/"pilot-design.json"))

    def test_setup_and_pilot_charged(self):
        data = load(ROOT/"pilot.json")["cases"]
        table = rows(load(ROOT/"pilot-design.json"),data)
        self.assertEqual(len(table),40)
        for r in table:
            if r["policy"]=="pilot":
                raw = data[r["name"]]
                self.assertEqual(r["total_ns"]-100*r["online_ns"],
                                 raw["overhead"]+sum(v["total"] for v in raw["setup"].values()))
            else:
                self.assertEqual(r["extra_ns"],0)

    def test_no_leakage(self):
        data = load(ROOT/"pilot.json")["cases"]
        first = next(iter(data.values()))
        first["inputs"][-1] = first["inputs"][0]
        with self.assertRaises(ValueError):
            rows(load(ROOT/"pilot-design.json"),data)
