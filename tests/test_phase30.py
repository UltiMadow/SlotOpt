"""Control the absorption rule from real instruction sequences."""
from copy import deepcopy
import unittest

import numpy as np

from benchmarks.phase30.design import ROOT, corpus, family, normalized, direct_offsets
from benchmarks.phase30.online import smoke_cases
from benchmarks.phase30.probe import summarize
from benchmarks.phase30.study import evaluate, frozen, rebuild
from benchmarks.polynomials import difference
from slotopt.absorption import checked, distribute, reads
from slotopt.contextual import digest
from slotopt.dag import source_for
from slotopt.replay import load

SRC = corpus()["twins-dense-8-1"]
SEED = smoke_cases(SRC)[0][1]


class AbsorbTests(unittest.TestCase):
    def test_four_slots(self):
        x = np.array([2,7,2,7])
        a = np.array([1,1,0,0])
        b = 1-a
        d = np.array([2,3,5,7])
        def rot(v,k):
            return np.roll(v,-k)
        y = a*x+b*rot(x,1)
        z = (d*rot(a,1))*rot(x,1)+(d*rot(b,1))*x
        self.assertEqual(list(y),[2,7,7,2])
        self.assertEqual(list(z),[14,21,10,14])
        np.testing.assert_array_equal(z,d*rot(y,1))
        self.assertFalse(np.array_equal(x+b*rot(x,1),y))

    def test_only_selected_reads(self):
        routes = reads(SEED)
        self.assertEqual(routes[2].route,routes[3].route)
        for edit in [(2,),(3,),(2,3)]:
            p,t = checked(SEED,edit,expected_source=digest(SRC))
            self.assertEqual(p.graph.counts().masks,0 if len(edit)==2 else 2)
            self.assertIsNone(difference(*t[:2]))
            self.assertEqual(set(reads(t)),{2,3}-set(edit))
            self.assertEqual(len(p.graph.outputs),3)
            for i in edit:
                self.assertEqual(normalized(t,i),direct_offsets(SRC["nodes"][i-1]["weights"]))

    def test_batch(self):
        a = np.arange(64).reshape(8,8)
        src = source_for(8,2,[("square",0),(a,1),(a.T,1)],[2,3,1])
        for edit,t in smoke_cases(src):
            self.assertIsNone(difference(*t[:2]))
            self.assertTrue(all(op[2]%2==0 for op in t[1]["ops"] if op[0]=="rotate"))

    def test_zero_map(self):
        w = np.zeros((8,8))
        src = source_for(8,1,[("square",0),(w,1),(w,1)],[2,3])
        t = smoke_cases(src)[0][1]
        p,_ = checked(t,[2,3],expected_source=digest(src))
        self.assertEqual(p.graph.counts().products,2)

    def test_bad_consumer(self):
        for s in [(1,),(2,2),(True,),(9,)]:
            with self.assertRaises(ValueError):
                distribute(SEED,s)

    def test_rejected_seed(self):
        t = deepcopy(SEED)
        next(op for op in t[1]["ops"] if op[0]=="mask")[2][0] = 2
        with self.assertRaises(ValueError):
            checked(t,[2],expected_source=digest(SRC))

    def test_pinned_source(self):
        with self.assertRaises(ValueError):
            checked(SEED,[2],expected_source="wrong")

    def test_public_order(self):
        t = deepcopy(SEED)
        t[1]["outputs"].reverse()
        with self.assertRaises(ValueError):
            checked(t,[2],expected_source=digest(SRC))

    def test_no_route_on_direct(self):
        d = family(SRC)
        plan = next(p for p in d.enumerate_paths() if all(
            c.edge is None or c.edge.src=="periodic" for c in p.choices))
        self.assertFalse(reads(d.export(plan)))

    def test_frozen(self):
        data = frozen()
        self.assertEqual(len(data),36)
        self.assertEqual(evaluate(SRC),data["twins-dense-8-1"])
        for name,r in data.items():
            for m in ("fixed","flexible"):
                self.assertLessEqual(r[m]["extended"]["ns"],r[m]["post"]["ns"])
                self.assertLessEqual(r[m]["post"]["ns"],r[m]["original"]["ns"])
        rebuild(SRC,data["twins-dense-8-1"]["flexible"]["absorbed"])

    def test_paired_probe(self):
        data = load(ROOT/"probe.json")
        self.assertEqual(len(data["cases"]),3)
        for row in data["cases"].values():
            self.assertEqual(summarize(row["trials"]),{k:row[k] for k in ("online","service")})
