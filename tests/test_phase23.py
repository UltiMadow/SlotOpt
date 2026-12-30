"""Exact rewrite properties, calibration, and complete Phase 23 archive replay."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest
from xml.etree import ElementTree

from benchmarks.phase23.analysis import (decode, erase, first_diff, fold, inspect_masks, masks,
                                         optimize, serial, wins)
from benchmarks.phase23.controls import fixtures, pair
from benchmarks.phase23.design import canonical, manifest
from benchmarks.phase23.report import checked, index, produce
from benchmarks.polynomials import difference, target_maps
from slotopt.ir import Builder
from slotopt.validation import validate


DATA = Path("results/phase23")


def read(name):
    return json.loads((DATA/name).read_text())


def maps(g, packed=None):
    if packed is None:
        packed = list(range(g.width))
    return target_maps(dict(features=g.width,batch=1,input=packed),serial(g))


class ErasureTests(unittest.TestCase):
    def test_shared_mask_uses_all_branches(self):
        single,both = pair(True)
        for (src,t),can_remove in [((single[0],single[1]),True),(both,False)]:
            g = decode(t)
            out, log = optimize(g,src["input"],"A")
            self.assertEqual(bool(log),can_remove)
            self.assertIsNone(difference(src,serial(out)))
            self.assertEqual(difference(src,serial(erase(g,3))) is None,can_remove)
        self.assertEqual(difference(*pair(False)[1])[:3],(1,0,(0,0)))
        self.assertEqual(validate(*single).status,"REJECT")

    def test_demand_and_common_mask_fusion_really_differ(self):
        # Outside the sample frame. Only one addend carries an upstream mask.
        b = Builder(4)
        m = [1,0,1,0]
        masked = b.mul(0,m,mask=True)
        g = b.finish(b.mul(b.add(masked,0),m,mask=True))
        local,l = optimize(g,list(range(4)),"C")
        joint,a = optimize(g,list(range(4)),"A")
        self.assertEqual(l,[])
        self.assertEqual(a,[[1,"demand"]])
        self.assertEqual(maps(g),maps(joint))
        self.assertTrue(wins(vars(joint.counts()),vars(local.counts())))

    def test_recompute_after_every_deletion(self):
        # Each deletion in isolation is legal. Removing both would be wrong.
        b = Builder(4)
        x = b.mul(0,[0,1,1,0],mask=True)
        g = b.finish(b.mul(x,[0,1,1,0],mask=True))
        for r in masks(g):
            self.assertEqual(maps(erase(g,r)),maps(g))
        for mode in ("A","C","CA"):
            h,trace = optimize(g,list(range(4)),mode)
            self.assertEqual(len(trace),1)
            self.assertEqual(maps(g),maps(h))

    def test_public_zero_is_observed(self):
        b = Builder(4)
        r = b.mul(0,[1,1,0,0],mask=True)
        g = b.finish(b.mul(r,[1,0,0,0]),r)
        self.assertFalse(optimize(g,list(range(4)),"A")[1])
        self.assertIsNone(fold(g,r,True))
        self.assertEqual(first_diff(maps(g),maps(erase(g,r)))[:2],[1,2])

    def test_known_padding_and_rotation(self):
        b = Builder(4)
        g = b.finish(b.mul(b.rotate(0,1),[1,0,1,1],mask=True))
        packed = [0,1,"zero",2]
        h,trace = optimize(g,packed,"Z")
        self.assertEqual(trace,[[2,"zero"]])
        self.assertEqual(maps(g,packed),maps(h,packed))
        self.assertFalse(optimize(g,list(range(4)),"Z")[1])

    def test_fold_across_square_and_rotation(self):
        b = Builder(4)
        r = b.mul(0,[0,1,0,1],mask=True)
        g = b.finish(b.mul(b.rotate(b.square(r),1),[2,-1,3,5]))
        h = fold(g,1,False)
        self.assertEqual(h.ops[-1].weights,(2,0,3,0))
        self.assertEqual(maps(h),maps(g))
        self.assertNotEqual(maps(erase(g,1)),maps(g))

    def test_all_zero_mask_and_empty_paths(self):
        b = Builder(3)
        g = b.finish(b.mul(0,[0,0,0],mask=True))
        self.assertEqual(optimize(g,[0,1,2],"A")[1],[])
        with self.assertRaises(ValueError):
            erase(g,0)

    def test_random_small_shared_dags(self):
        rng = random.Random(2319)
        for _ in range(120):
            b = Builder(4)
            x = b.mul(0,[rng.randrange(2) for _ in range(4)],mask=True)
            x = b.square(x) if rng.randrange(2) else x
            y = b.rotate(x,rng.randrange(1,4))
            y = b.add(y,rng.choice([x,0]))
            y = b.mul(y,[rng.randrange(2) for _ in range(4)],mask=True)
            y = b.mul(y,[rng.randrange(-1,2) for _ in range(4)])
            g = b.finish(y,x) if rng.randrange(3)==0 else b.finish(y)
            packed = [0,1,0,rng.choice(["zero",2])]
            wanted = maps(g,packed)
            for mode in ("Z","F","C","A","CA"):
                h,_ = optimize(g,packed,mode)
                self.assertEqual(wanted,maps(h,packed))
                h.schedule()


class Phase23ArchiveTests(unittest.TestCase):
    def test_frozen_split_and_denominators(self):
        m = read("manifest.json")
        self.assertEqual(m,manifest())
        dev,held = ({s["template"] for s in m["samples"] if s["split"]==group}
                    for group in ("dev","held"))
        self.assertFalse(dev & held)
        self.assertEqual(Counter(s["split"] for s in m["samples"]),{"held":28,"dev":106})
        raw = [json.loads(s) for s in (DATA/"raw.jsonl").read_text().splitlines()]
        self.assertEqual(len(raw),356)
        self.assertEqual(len(list(index(raw))),106)
        with self.assertRaises(ValueError):
            list(index(raw[:-1]))
        self.assertEqual(sum("public_mask_counterexample" in r for r in raw),4)

    def test_replay_all_published_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"replay"
            produce(DATA/"raw.jsonl",dest)
            for p in dest.iterdir():
                self.assertEqual(p.read_bytes(),(DATA/p.name).read_bytes(),p.name)
        ElementTree.parse(DATA/"slot-demand.svg")

    def test_replay_rejects_altered_input_or_instructions(self):
        raw = next(x for x in map(json.loads,(DATA/"raw.jsonl").read_text().splitlines())
                   if x["status"]=="EXACT")
        for field in ("logical","interface","target"):
            bad = deepcopy(raw)
            bad[field] = "0"*64
            with self.assertRaises(ValueError):
                checked(bad)

    def test_upstream_trace_and_first_wrong_public_slot(self):
        for name,r,period in (("unary-sum-twice",5,4),("regression-sum11-256",7,8)):
            data = read(name+".json")
            f = data["original"]
            g = decode(f["target"])
            wanted = target_maps(f["src"],f["target"])
            self.assertEqual(wanted,target_maps(f["src"],data["optimized"]))
            tests = inspect_masks(g,f["src"],f["origins"],wanted)
            self.assertEqual(tests[0]["need"],list(range(0,g.width,period)))
            self.assertIsNone(tests[0]["difference"])
            self.assertEqual(tests[1]["difference"],[0,period,[1],"0","1"])
            self.assertEqual(data["edits"],[[r,"demand"]])

    def test_gate_does_not_count_the_grid(self):
        d = read("summary.json")
        self.assertEqual(d["gate"],"NOT_MET")
        self.assertEqual(d["qualifying"],[])
        for k,n,s,m in [("upstream",11,2,63),("grid",76,62,150)]:
            part=d[k]
            self.assertEqual(part["trial_masks"],m)
            self.assertEqual(part["same_A_C"],n)
            self.assertEqual(part["safe"],s)
            self.assertEqual(part["missed"],0)

    def test_calibration(self):
        c = read("controls.json")
        # Graph offsets are tuples in memory and JSON arrays in the archive.
        self.assertEqual(canonical(fixtures()), canonical(c["fixtures"]))
        self.assertEqual(len(c["structure"]["bert"]),12)
        self.assertEqual(c["structure"]["bcsstk01"]["occupied"],{"48":34,"64":44})
        self.assertEqual(sum(r.get("masks",0) for r in c["relayouts"]),187)
        self.assertFalse(any(r.get("safe") for r in c["relayouts"]))
