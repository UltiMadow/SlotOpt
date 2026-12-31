"""Finite uncertainty search, independent physical oracle and evidence regressions."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from benchmarks.phase29.design import MODEL, case, files, generated, names
from benchmarks.phase29.diagnose import charges, deployment
from benchmarks.phase29.freeze import parameters, records
from benchmarks.phase29.history import rank
from benchmarks.phase29.opportunities import describe
from benchmarks.phase29.profiles import ROOT, SPEC, scenarios
from benchmarks.phase29.report import compare, measured
from examples.robust import deploy
from slotopt.bridge import VerifiedPlan
from slotopt.chain_search import Infeasible
from slotopt.contextual import digest, optimize, price
from slotopt.dag import DAG, source_for
from slotopt.dag_lowering import lower
from slotopt.replay import load
from slotopt.robust import (Portfolio, Settings, contexts, decide, no_worse, retain,
                            search, switch, worst)

ARCHIVE = load(ROOT/"calibration.json")
W = np.array([[1,2,0,0],[0,1,2,0],[0,0,1,2],[2,0,0,1]])
SRC = source_for(4,1,[(W,0),(W.T,1),(W,1)],[2,3])


def example():
    group = deepcopy(scenarios(32,ARCHIVE)[0][:2])
    for p in group:
        p["slots"] = 16
    other = deepcopy(group)
    for p in other:
        p["setup"]["rotation_key"] *= 9
        for r in p["prices"]:
            r["rotate"] *= 3
            r["fast"] *= 2
    return [group,other]


def physical(src,days,widths,calls):
    """Do not use DAG.extend, the planner or its cost table to score any path."""
    for group in zip(*days,strict=True):
        dag = DAG(src,group[0],widths=widths)
        for choices in product(*dag.stages):
            order = ["periodic"]
            for (_,parent),c in zip(dag.nodes,choices,strict=True):
                if order[parent]!=c.edge.src and "periodic" not in (order[parent],c.edge.src):
                    break
                order.append(c.dst)
            else:
                triple = lower(dag,SimpleNamespace(choices=choices),src)
                plan = VerifiedPlan.from_case(triple,expected_source=digest(src))
                if plan.graph.counts().depth<=group[0]["depth"]:
                    yield tuple(price(plan,p,calls).total_ns for p in group)


class FrontierTests(unittest.TestCase):
    def test_physical_cartesian_product(self):
        days = example()
        for calls in (1,100):
            options = set(physical(SRC,days,[2],calls))
            expected = {x for x in options if not any(no_worse(y,x) for y in options-{x})}
            front = search(SRC,days,widths=[2],settings=Settings(calls))
            self.assertEqual({v.costs for v in front.options},expected)

    def test_no_merge(self):
        src = generated("asymmetric",8)
        days,params = parameters(src,ARCHIVE)
        dp = search(src,days,**params)
        full = search(src,days,exhaustive=True,**params)
        self.assertGreater(len(dp.options),1)
        self.assertGreater(dp.pruned,0)
        self.assertLess(dp.visits,full.visits)
        self.assertEqual(dp.ideal,full.ideal)
        for item in full.options:
            self.assertTrue(any(no_worse(q.costs,item.costs) for q in dp.options))
        for item in dp.options:
            item.materialize(expected_source=digest(src))

    def test_identical_scenarios(self):
        day = example()[0]
        front = search(SRC,[day,day],widths=[1,2])
        single = optimize(SRC,day,widths=[1,2],calls=100)
        self.assertEqual(front.ideal,(single.score,)*2)
        self.assertEqual(len(front.options),1)

    def test_budget(self):
        with self.assertRaisesRegex(RuntimeError,"budget"):
            search(SRC,example(),widths=[2],settings=Settings(limit=2))

    def test_key_and_reserve(self):
        for s in [Settings(key_cap=0),Settings(reserve=2)]:
            with self.assertRaises(Infeasible):
                search(SRC,example(),widths=[2],settings=s)
        choice = search(SRC,example(),widths=[2],settings=Settings(reserve=1)).choose()
        self.assertEqual(choice.depth,3)
        choice.materialize(expected_source=digest(SRC))

    def test_settings(self):
        for kw in [dict(calls=True),dict(calls=0),dict(reserve=-1),dict(key_cap=1.0),dict(limit=0)]:
            with self.assertRaises(ValueError):
                Settings(**kw)

    def test_alignment(self):
        days = example()
        days[1].reverse()
        self.assertEqual([g[0]["depth"] for g in contexts(days,16)],[2,3])
        days[1].pop()
        with self.assertRaises(ValueError):
            contexts(days,16)
        with self.assertRaises(ValueError):
            contexts([],16)

    def test_profile_contract(self):
        for field,value in (("openfhe","different"),("ring",2**15),("mode","changed"),
                            ("scales",[1.,2.,3.])):
            days = example()
            days[1][0][field] = value
            with self.assertRaises(ValueError):
                contexts(days,16)

    def test_recount_checks_all_columns(self):
        opt = search(SRC,example(),widths=[2]).choose()
        bad = replace(opt,costs=(opt.costs[0],opt.costs[1]+1))
        with self.assertRaisesRegex(ValueError,"ledger"):
            bad.materialize(expected_source=digest(SRC))
        with self.assertRaisesRegex(ValueError,"source digest"):
            opt.materialize(expected_source="bad")
        with self.assertRaisesRegex(ValueError,"UNKNOWN"):
            opt.materialize(expected_source=digest(SRC),budget=1)

    def test_cli(self):
        with TemporaryDirectory() as d:
            folder = Path(d)/"checked"
            record = deploy(SRC,example(),folder,widths=[2])
            self.assertEqual(load(folder/"deployment.json")["ids"],list(record["ids"]))
            with self.assertRaises(FileExistsError):
                deploy(SRC,example(),folder,widths=[2])

class PolicyTests(unittest.TestCase):
    def test_pareto_crossing(self):
        front = []
        for v in [(2,9),(6,6),(9,2),(2,9),(9,9),(4,4)]:
            retain(front,SimpleNamespace(costs=v))
        self.assertEqual([v.costs for v in front],[(2,9),(9,2),(4,4)])
        # Minimizing a scalar max at a prefix loses the winner after an
        # identical asymmetric continuation with costs (10,0).
        self.assertGreater(max(2,9),max(4,4))
        self.assertLess(max(2+10,9),max(4+10,4))

    def test_worst_exact(self):
        self.assertEqual(worst((4,10),(3,9)),Fraction(1,3))
        for v,w in [((1,),(0,)),((1,),()),((1,2),(1,))]:
            with self.assertRaises(ValueError):
                worst(v,w)
        with self.assertRaises(ValueError):
            no_worse((1,),())

    def test_minimax_can_be_neither_point(self):
        opts = tuple(SimpleNamespace(costs=v) for v in [(100,151),(200,100),(130,130)])
        front = Portfolio(opts,(100,100),0,0,0)
        self.assertIs(front.choose(),opts[2])
        self.assertIs(front.choose("mean"),opts[0])
        with self.assertRaises(ValueError):
            front.choose("invalid")

    def test_strict_margin(self):
        self.assertFalse(switch([100],[99],margin_percent=1))
        self.assertTrue(switch([100],[98],margin_percent=1))
        self.assertFalse(switch([100,100],[100,98]))
        with self.assertRaises(ValueError):
            switch([100],[98],margin_percent=-1)
        with self.assertRaises(ValueError):
            switch([],[])

    def test_guard_omits_first_column(self):
        self.assertFalse(switch([10,20],[11,15]))
        self.assertTrue(switch([20],[15]))
        days = example()
        initial = decide(SRC,days[:1],widths=[2])[1]
        self.assertIs(initial["guard"],initial["incumbent"])
        # Make the first and second calibration prefer different depths.
        days[0][1]["setup"]["context"] += 10**11
        days[1][0]["setup"]["context"] += 10**14
        _,q = decide(SRC,days,widths=[2])
        self.assertNotEqual(q["incumbent"].depth,q["robust"].depth)
        self.assertIs(q["guard"],q["robust"])

    def test_past_prices_only(self):
        cols = [dict(a=10,b=9),dict(a=1,b=100)]
        a = rank("a",cols[:1])
        self.assertEqual(a["guard"],"b")
        self.assertEqual(rank("a",cols)["guard"],"a")
        self.assertEqual(rank("a",cols[:1]),a)
        with self.assertRaises(ValueError):
            rank("a",cols+[dict(a=1)])


class ExperimentTests(unittest.TestCase):
    def test_locked(self):
        self.assertEqual(files(),load(ROOT/"lock.json")["files"])
        self.assertEqual(list(records()),names())

    def test_frozen_oracles(self):
        for r in records().values():
            if r["group"]=="generated":
                self.assertEqual(r["oracle"]["point_checks"],17)
            opts = r["policies"]
            for k,m in opts.items():
                self.assertEqual(m["ids"][0],r["source"])
                self.assertEqual(m["total"],[SPEC["calls"]*a+b for a,b in zip(m["online"],m["setup"])])
                self.assertEqual(m["regret"],float(worst(m["total"],r["ideal"])))
                self.assertLessEqual(opts["robust"]["regret"],m["regret"])

    def test_missing_scenario(self):
        a = deepcopy(ARCHIVE)
        a["observations"]["512"].pop()
        with self.assertRaises(ValueError):
            scenarios(512,a)

    def test_missing_round_or_charge(self):
        r = records()["twins-8"]
        for label in ["setup","samples","bindings","planning"]:
            d = load(ROOT/"first/twins-8.json")
            d[label].pop()
            with self.assertRaises(ValueError):
                measured(d,r["policies"])

    def test_comparison_alias_and_setup(self):
        r = dict(times=dict(a=[3]*15,b=[4]*15),setup=dict(a=120,b=1))
        out = compare([r,r],"a","b",0)
        self.assertEqual(out["service"],"win")
        self.assertEqual(out["online"],"loss")
        self.assertEqual(compare([r,r],"b","b",0)["service"],"same")

    def test_attribution(self):
        src = generated("asymmetric",8)
        days,params = parameters(src,ARCHIVE)
        _,opts = decide(src,days,**params)
        for key in ("latest","robust"):
            choice = opts[key]
            plan,_ = choice.materialize(expected_source=digest(src))
            for p in choice.profiles:
                breakdown,groups = charges(plan.graph,p)
                self.assertEqual(sum(breakdown.values()),price(plan,p,100).online_ns)
                self.assertEqual(sum(int(s.split("x")[1]) for s in groups.split()),
                                 plan.graph.counts().rotations)

    def test_real_demands_exclude_public_outputs(self):
        src = generated("asymmetric",32)
        days,params = parameters(src,ARCHIVE)
        opt = search(src,days,**params).choose()
        p,_ = opt.materialize(expected_source=digest(src))
        counts = describe(p)
        self.assertEqual(counts["cuts"],4)
        self.assertEqual(counts["unused"],24)
        self.assertEqual(counts["masks"],6)
        self.assertEqual(counts["erasable"],0)

    def test_compiler_charged_once_on_aliases(self):
        name = "mix-8"
        r = records()[name]
        runs = [measured(load(ROOT/d/(name+".json")),r["policies"]) for d in ("first","repeat")]
        for row,d in zip(deployment(name,3,r,runs),runs,strict=True):
            self.assertTrue(row["same"])
            self.assertEqual(row["deployed_saving_ns"],d["plan"]["latest"]-d["plan"]["robust"])

    @unittest.skipUnless(MODEL.is_file(),"optional pinned BERT fixture")
    def test_bert_sources(self):
        for name in ["qkv-0","ffn-0","qkv-1","ffn-1"]:
            src,tokens,ref = case(name)
            self.assertEqual(digest(src),records()[name]["source"])
            self.assertEqual(ref(tokens[:,:1])[0].shape,(512,))


if __name__=="__main__":
    unittest.main()
