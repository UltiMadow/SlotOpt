"""Whole-DAG deployment regression, including a non-DP physical price oracle."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from benchmarks.phase28.calibrate import ROOT
from benchmarks.phase28.design import cases, checksum, lock
from benchmarks.phase28.freeze import bind, prior
from benchmarks.phase28.online import identity
from benchmarks.phase28.report import classify, costs, interval, paired, representative
from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.chain_search import Infeasible
from slotopt.contextual import (check_profile, compatible, digest, optimize, price,
                                select_pool)
from slotopt.dag import DAG, source_for
from slotopt.dag_lowering import lower
from slotopt.replay import load

PROFILES = load(ROOT/"calibration.json")["profiles"]
FROZEN = load(ROOT/"selection.json")
W = np.array([[1,2,0,0],[0,1,2,0],[0,0,1,2],[2,0,0,1]])
FORK = source_for(4,1,[(W,0),(W.T,1),(W,1)],[2,3])


def artificial(d=3):
    rows = []
    for i in range(d+1):
        row = dict(rotate=10+i, prep=7+i, fast=4+i, add=1+i)
        if i < d:
            row.update(mul=8+i, square=12+i)
        rows.append(row)
    return dict(depth=d, slots=16, openfhe="test", mode="FLEXIBLEAUTOEXT", unit="ns",
                ring=16384, scaling_mod_bits=50, scales=[1.0]*(d+1), prices=rows,
                mixed={f"{x},{y}":4*x+3*y+1 for x in range(d+1) for y in range(d+1) if x != y},
                setup=dict(context=80, square_key=20, rotation_key=50, encode=3))


def physical_options(dag, profile, calls):
    """Traverse a Cartesian product without visiting extend(), solve() or frontier()."""
    for seq in product(*dag.stages):
        names = ["periodic"]
        possible = True
        for (op,*parents), c in zip(dag.nodes, seq, strict=True):
            dst = c.edge.src if c.edge else c.dst
            for parent in parents:
                src = names[parent]
                if src != dst and ("periodic" not in (src,dst) or
                                   (isinstance(op,str) and op == "square")):
                    possible = False
            names.append(c.dst)
        if not possible:
            continue
        triple = lower(dag, SimpleNamespace(choices=seq), FORK)
        plan = VerifiedPlan.from_case(triple)
        if plan.graph.counts().depth <= profile["depth"]:
            yield price(plan, profile, calls).total_ns


class DeploymentTests(unittest.TestCase):
    def test_independent_cartesian_physical_oracle(self):
        p = artificial(3)
        dag = DAG(FORK,p,widths=(2,))
        for calls in (1,100):
            cheap = min(physical_options(dag,p,calls))
            result = optimize(FORK,[p],calls=calls,widths=(2,))
            self.assertEqual(result.score, cheap)

    def test_charge_shared_group_once(self):
        source = source_for(4,1,[(W,0),(W,0)],[1,2])
        p = artificial()
        chosen = optimize(source,[p],calls=3,widths=[2],canonical=True)
        dep, _ = chosen.materialize(expected_source=digest(source))
        counts = dep.plan.graph.counts()
        self.assertEqual(counts.rotations, 1)
        self.assertEqual(dep.cost.setup_ns, 80+50+4*3)
        self.assertEqual(dep.cost.online_ns, 10+4*8+2*2)
        self.assertEqual(dep.cost.total_ns, chosen.score)

    def test_key_fee_changes_merge_decision(self):
        p = artificial(3)
        p["setup"]["rotation_key"] = 100000
        cold = optimize(FORK,[p],calls=1,widths=[1,2])
        brute = optimize(FORK,[p],calls=1,widths=[1,2],exhaustive=True)
        self.assertEqual(cold.score, brute.score)
        self.assertEqual(cold.path.offsets, brute.path.offsets)

    def test_key_cap_and_reserve(self):
        for opts in (dict(key_cap=0), dict(reserve=2)):
            with self.assertRaises(Infeasible):
                optimize(FORK,[artificial()],widths=[2],calls=1,**opts)
        q = optimize(FORK,[artificial(2),artificial(3)],widths=[2],calls=10,reserve=1)
        self.assertEqual(q.profile["depth"],3)
        self.assertLessEqual(max(q.path.levels),2)

    def test_no_silent_truncation(self):
        with self.assertRaises(RuntimeError):
            optimize(FORK,[artificial()],calls=3,widths=[1,2],limit=1)

    def test_wrong_contract_and_recount(self):
        result = optimize(FORK,[artificial()],calls=1,widths=[2])
        with self.assertRaisesRegex(ValueError,"source digest"):
            result.materialize(expected_source="incorrect")
        with self.assertRaisesRegex(ValueError,"physical program"):
            replace(result,score=result.score+1).materialize(expected_source=digest(FORK))
        with self.assertRaisesRegex(ValueError,"UNKNOWN"):
            result.materialize(expected_source=digest(FORK),budget=1)

    def test_profile_validation(self):
        for field, invalid in [("mode","other"),("prices",[]),("mixed",{}),
                               ("unit","ms"),("ring",16),("scaling_mod_bits",52)]:
            p = artificial()
            p[field] = invalid
            with self.assertRaises(ValueError):
                check_profile(p)
        for value in (-1, True, 3.4):
            p = artificial()
            p["setup"]["rotation_key"] = value
            with self.assertRaises(ValueError):
                check_profile(p)

    def test_incompatible_contexts(self):
        a,b = artificial(2),artificial(3)
        b["openfhe"] = "another build"
        with self.assertRaises(ValueError):
            compatible([a,b],16)
        with self.assertRaises(ValueError):
            compatible([a,a],16)
        with self.assertRaises(Infeasible):
            compatible([a],64)

    def test_only_verified_same_source_pool(self):
        dep,_ = optimize(FORK,[artificial()],calls=2,widths=[2]).materialize(expected_source=digest(FORK))
        for choices,trusted in [([],digest(FORK)),([dep.plan],"bad"),([dep.plan.graph],digest(FORK))]:
            with self.assertRaises(ValueError):
                select_pool(choices,[artificial()],2,expected_source=trusted)
        with self.assertRaises(TypeError):
            price(dep.plan.graph,artificial(),1)
        with self.assertRaises(Infeasible):
            select_pool([dep.plan],[artificial()],2,expected_source=digest(FORK),key_cap=0)


class ProtocolTests(unittest.TestCase):
    def test_lock(self):
        self.assertEqual(lock(), load(ROOT/"lock.json"))
        self.assertEqual(checksum(ROOT/"selection.json"), (ROOT/"selected.sha256").read_text().strip())
        self.assertEqual(FROZEN["lock"], checksum(ROOT/"lock.json"))

    def test_masks_replayed(self):
        old = prior(PROFILES)
        self.assertEqual(old, FROZEN["diagnostic"])
        self.assertEqual(len(old),48)
        self.assertTrue(all(r["choice"] == ("seed" if r["mode"]=="fixed" else "J") for r in old))

    def test_frozen_graphs(self):
        self.assertEqual(len(cases()),12)
        for name, src in cases().items():
            rec = FROZEN["cases"][name]
            self.assertEqual(rec["source"],digest(src))
            for pid, triple in rec["artifacts"].items():
                plan = bind(triple,digest(src))
                self.assertEqual(pid,plan.program_id)
                self.assertIsNone(difference(*triple[:2]))
            for check in rec["enumeration"]:
                key = f'joint{check["calls"]}'
                self.assertEqual(check["score"],rec["policies"][key]["stats"]["score"])

    def test_ledger_consistency(self):
        for rep,folder in enumerate(("first","repeat")):
            for name, rec in FROZEN["cases"].items():
                policies = rec["policies"]
                raw = load(ROOT/folder/(name+".json"))
                times, _ = paired(raw["samples"], {identity(m) for m in policies.values()})
                result = costs(name,policies,raw,times,rep)
                for row in result.values():
                    self.assertEqual(row["setup_ns"],row["search_lower_ns"]+row["verify_bind_ns"]+row["backend_ns"])
                    self.assertEqual(row["total100_ns"],row["setup_ns"]+100*row["online_ns"])

    def test_drop_and_mismatch(self):
        raw = load(ROOT/"first/fork-b1.json")["samples"]
        keys = {r["key"] for r in raw}
        with self.assertRaises(ValueError):
            paired(raw[:-1],keys)
        for change in ({"key":"different"},{"input_id":"different"},{"max_abs":float("nan")},
                       {"max_abs":0.01},{"elapsed_ns":0},{"position":900}):
            with self.assertRaises(ValueError):
                paired([dict(raw[0],**change),*raw[1:]],keys)
        with self.assertRaises(ValueError):
            representative([dict(trial=0,total_ns=3,a=2)],1,["a"])

    def test_interval(self):
        left = [100]*15
        self.assertEqual(interval(left,[20]*15,9),(80,80,80))
        self.assertEqual(classify(False, [(3,1,4)]*2),"win")
        self.assertEqual(classify(False, [(-3,-4,-1)]*2),"loss")
        self.assertEqual(classify(False, [(3,0,4),(3,1,4)]),"uncertain")
        self.assertEqual(classify(True, [(0,0,0)]*2),"same")
        with self.assertRaises(ValueError):
            classify(True, [(3,1,4)]*2)
        with self.assertRaises(ValueError):
            interval(left[:-1],left,9)


if __name__ == "__main__":
    unittest.main()
