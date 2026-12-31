"""Hidden boundaries, transport integrity, adversarial edits and held evidence."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import unittest

from benchmarks.phase33.blind import inputs, sealed
from benchmarks.phase33.design import ROOT, SPEC, signatures
from benchmarks.phase33.evaluate import edits
from benchmarks.phase33.post.diagnose import bounds, unshare
from benchmarks.polynomials import difference
from examples.shared_dag import export,verify_export
from slotopt.contextual import digest
from slotopt.replay import load
from slotopt.shared import (NoWitness, Unknown, recover, replay, check_transport)


def fixture(links,last):
    ident = [[1,0],[0,1]]
    nodes = [dict(op="linear",args=[p],weights=ident) if type(p) is int
             else dict(op="add",args=list(p)) for p in links]
    return dict(version=1,features=2,batch=1,input=[0,1],nodes=nodes,
                outputs=[dict(node=len(nodes),slots=last)])


def backtrack():
    src = fixture([0,0,(1,2),3],[0,1])
    # r6 is a masked reassembly, not the source addition. r3 really adds the two reads.
    t = dict(version=1,width=2,ops=[["rotate",0,1],["rotate",0,1],["add",1,2],
             ["mask",3,[1,0]],["mask",3,[0,1]],["add",4,5],["rotate",6,1]],outputs=[7])
    return src,t


FLAT = inputs("held")
DECISIONS = sealed("held")
JOIN = "join-16-2/interleaved"
S,T = FLAT[JOIN]["src"],FLAT[JOIN]["target"]
SID = digest(S)


class SearchTests(unittest.TestCase):
    def test_backtracking_needed(self):
        src,t = backtrack()
        r = recover(src,t,expected_source=digest(src))
        self.assertEqual(r.cuts,(1,2,3,7))
        self.assertEqual(r.trials,2)
        self.assertIsNone(difference(*r.case[:2]))
        with self.assertRaises(Unknown):
            recover(src,t,expected_source=digest(src),candidates=1)
        with self.assertRaises(NoWitness):
            recover(src,t,expected_source=digest(src),mode="common")

    def test_multiple_valid_witnesses(self):
        s = fixture([0,1],[1,0])
        t = dict(version=1,width=2,ops=[["rotate",j,1] for j in range(3)],outputs=[3])
        a,b = [recover(s,t,expected_source=digest(s),mode="given",cuts=(k,3)) for k in (1,2)]
        self.assertEqual(a.plan.program_id,b.plan.program_id)
        self.assertNotEqual(a.plan.witness_id,b.plan.witness_id)
        self.assertEqual(recover(s,t,expected_source=digest(s)).cuts,b.cuts)

    def test_shared_rotation(self):
        with self.assertRaisesRegex(NoWitness,"bypass"):
            recover(S,T,expected_source=SID,mode="common")
        a = recover(S,T,expected_source=SID)
        b = recover(S,unshare(T),expected_source=SID,mode="common")
        self.assertIsNone(difference(*b.case[:2]))
        self.assertLess(len(a.plan.graph.ops),len(b.plan.graph.ops))

    def test_unspecified_internal_slots(self):
        v = FLAT["nested-32-3/interleaved"]
        s,t = v["src"],v["target"]
        a = recover(s,t,expected_source=digest(s))
        self.assertTrue(any("any" in b["slots"] for b in a.case[2]["blocks"]))
        for o in s["outputs"]:
            slots = a.case[2]["blocks"][o["node"]-1]["slots"]
            self.assertIn("zero",slots)
            self.assertNotIn("any",slots)
        with self.assertRaises(NoWitness):
            recover(s,t,expected_source=digest(s),mode="full_no_demand")

    def test_physical_edge_dominance(self):
        s,t = backtrack()
        t["ops"][4][1] = 0
        self.assertIsNotNone(difference(s,t))
        with self.assertRaises(NoWitness):
            recover(s,t,expected_source=digest(s))

    def test_explicit_anchor_requirements(self):
        with self.assertRaises(ValueError):
            recover(S,T,expected_source=SID,cuts=[1])
        with self.assertRaises(NoWitness):
            recover(S,T,expected_source=SID,mode="given",cuts=[1]*len(S["nodes"]))
        with self.assertRaises(ValueError):
            recover(S,T,expected_source="wrong")

    def test_work_bound(self):
        with self.assertRaises(Unknown):
            recover(S,T,expected_source=SID,budget=5)
        for n in (True,-1,0):
            with self.assertRaises(ValueError):
                recover(S,T,expected_source=SID,candidates=n)

    def test_unsupported(self):
        s = deepcopy(S)
        s["nodes"][0]["weights"][0][0] = 2
        with self.assertRaises(Unknown):
            recover(s,T,expected_source=digest(s))
        t = deepcopy(T)
        t["ops"][0] = ["mul",0,[1]*16]
        with self.assertRaises(Unknown):
            recover(S,t,expected_source=SID)

    def test_invalid_opcode_or_edge(self):
        for ins in (["rotate",0,16],["add",0,1],["mask",0,[0]*3],
                    ["mask",0,[True]*16],["rotate",False,1]):
            t = deepcopy(T)
            t["ops"][0] = ins
            with self.assertRaises(NoWitness):
                recover(S,t,expected_source=SID)

    def test_padding_and_batch_mutations(self):
        v = FLAT["fan-16-2/original"]
        s,t = v["src"],v["target"]
        ref = load(ROOT/"held/reference.json")["fan-16-2/original"]
        for kind,bad in edits(s,t,ref):
            if kind in ("batch","padding","duplicate","outputs"):
                self.assertIsNotNone(difference(s,bad))
                with self.assertRaises(NoWitness):
                    recover(s,bad,expected_source=digest(s))

    def test_old_programs_still_accepted(self):
        from benchmarks.phase32.study import flat_cases
        count = 0
        for _,s,t in flat_cases():
            self.assertEqual(recover(s,t,expected_source=digest(s)).original,digest(t))
            count += 1
        self.assertEqual(count,310)


class TransportTests(unittest.TestCase):
    def test_interleaved(self):
        a = recover(S,T,expected_source=SID)
        self.assertNotEqual(sorted(a.cuts),list(a.cuts))
        self.assertTrue(all(a.mapping[old]==end for old,end in zip(a.cuts,a.plan.ends)))
        self.assertEqual(signatures(S,T),signatures(S,a.case[1]))
        self.assertNotEqual(a.original,a.plan.program_id)
        self.assertEqual(a.plan.ids,replay(S,T,a.record(),expected_source=SID).ids)

    def test_transport_tamper(self):
        a = recover(S,T,expected_source=SID)
        for what in ("mask","add","rotate","outputs"):
            bad = deepcopy(a.case[1])
            if what=="outputs":
                bad["outputs"].reverse()
            else:
                op = next(op for op in bad["ops"] if op[0]==what)
                if what=="mask":
                    op[2][0] ^= 1
                elif what=="add":
                    op[2] = 0
                else:
                    op[2] = op[2]%15+1
            with self.assertRaises(NoWitness):
                check_transport(T,bad,a.mapping)

    def test_nonbijection(self):
        r = recover(S,T,expected_source=SID).record()
        r["mapping"][3] = r["mapping"][4]
        with self.assertRaises(NoWitness):
            replay(S,T,r,expected_source=SID)

    def test_wrong_original(self):
        ref = DECISIONS[JOIN]["results"]["full"]
        with self.assertRaises(NoWitness):
            replay(S,FLAT["join-16-2/original"]["target"],ref,expected_source=SID)

    def test_bad_cuts_ids_or_proof(self):
        for what in ("ids","cuts","evidence"):
            r = recover(S,T,expected_source=SID).record()
            if what=="evidence":
                r[what]["blocks"][0]["slots"][0] = "zero"
            else:
                r[what][0] = 0
            with self.assertRaises(ValueError):
                replay(S,T,r,expected_source=SID)

    def test_rebind_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"region"
            p = export(S,T,path)
            self.assertEqual(verify_export(S,T,path).ids,p.ids)
            raw = load(path/"program.json")
            raw["outputs"].reverse()
            (path/"program.json").write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                verify_export(S,T,path)

class EvaluationTests(unittest.TestCase):
    def test_no_overlap(self):
        summary = load(ROOT/"audit/summary.json")
        self.assertEqual(summary["false_accepts"],0)
        self.assertTrue(all(x["shared_with_dev"]==0 for x in summary["overlaps"].values()))
        self.assertEqual(summary["overlaps"]["topology"]["unique"],6)
        self.assertEqual(summary["methods"]["full"]["both"],48)
        self.assertEqual(summary["methods"]["full"]["matched"],96)

    def test_schedule_pairs(self):
        self.assertEqual(len(FLAT),96)
        for key,item in FLAT.items():
            if key.endswith("/original"):
                other = FLAT[key.replace("/original","/interleaved")]
                self.assertEqual(item["src"],other["src"])
                self.assertEqual(signatures(item["src"],item["target"]),
                                 signatures(other["src"],other["target"]))

    def test_held_replay(self):
        errors = load(ROOT/"ckks.json")["records"]
        self.assertEqual(list(errors),list(DECISIONS))
        for key,record in DECISIONS.items():
            s,t = FLAT[key]["src"],FLAT[key]["target"]
            p = replay(s,t,record["results"]["full"],expected_source=digest(s))
            self.assertEqual(errors[key]["status"],"OK")
            self.assertEqual(errors[key]["ids"],list(p.ids))
            self.assertLessEqual(errors[key]["max_abs"],SPEC["tolerance"])
            self.assertEqual(errors[key]["input"],errors[key.split("/")[0]+"/original"]["input"])

    def test_negative_ledger(self):
        with (ROOT/"audit/mutations.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),672)
        self.assertEqual(sum(r["wrong"]=="True" for r in rows),551)
        self.assertTrue(all((r["wrong"]=="False")== (r["status"]=="accepted") for r in rows))

    def test_error_factors(self):
        s,t = backtrack()
        p = recover(s,t,expected_source=digest(s)).plan
        # Entry 1 -> rotation 2 -> sum 5 -> complementary masks 6 and 1
        # -> reassembly 8 -> final rotation 9.
        self.assertEqual(bounds(p.graph),dict(peak_multiplier=2,output_multiplier=2,error_multiplier=9))


if __name__=="__main__":
    unittest.main()
