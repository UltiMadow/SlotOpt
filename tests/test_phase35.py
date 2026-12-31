from copy import deepcopy
import csv
from pathlib import Path
import unittest

from benchmarks.phase35 import cases
from slotopt.contextual import digest
from slotopt.regions import NoWitness, Unknown, recover, replay
from slotopt.replay import load


def tiny():
    return (dict(version=1,features=2,batch=1,input=[0,1],
                 nodes=[dict(op="linear",args=[0],weights=[[1,1]]),
                        dict(op="linear",args=[1],weights=[[1]])],
                 outputs=[dict(node=2,slots=[0,0])]),
            dict(version=1,width=2,ops=[["rotate",0,1],["add",0,1]],outputs=[2]))


class Regions(unittest.TestCase):
    def test_erased(self):
        s,t = tiny()
        with self.assertRaises(NoWitness):
            recover(s,t,expected_source=digest(s),mode="blocks")
        r,b = recover(s,t,expected_source=digest(s))
        self.assertNotEqual(b.original,b.plan.source_id)
        self.assertEqual(b.ids,replay(s,t,r,expected_source=digest(s)).ids)

    def test_source(self):
        s,t = tiny()
        r,_ = recover(s,t,expected_source=digest(s))
        d = digest(s)
        s["nodes"][0]["weights"][0][0]=0
        for sid in (d,digest(s)):
            with self.assertRaises(ValueError):
                replay(s,t,r,expected_source=sid)

    def test_receipt(self):
        s,t = tiny()
        r,_ = recover(s,t,expected_source=digest(s))
        for index in range(5):
            bad = deepcopy(r)
            bad["ids"][index]="stale"
            with self.assertRaises(ValueError):
                replay(s,t,bad,expected_source=digest(s))
        for changed in (dict(r,method="blocks"),dict(r,method="other"),dict(r,derived=s)):
            with self.assertRaises(ValueError):
                replay(s,t,changed,expected_source=digest(s))
        t["ops"][1][1:] = [1,0]
        with self.assertRaises(ValueError):
            replay(s,t,r,expected_source=digest(s))

    def test_damaged_shape(self):
        s,t = tiny()
        for v in (True,1.0,1<<80):
            s["nodes"][0]["weights"][0][0]=v
            with self.assertRaises(Unknown):
                recover(s,t,expected_source=digest(s))

    def test_budget(self):
        s,t = tiny()
        r,_ = recover(s,t,expected_source=digest(s))
        with self.assertRaises(Unknown):
            replay(s,t,r,expected_source=digest(s),budget=1)
        with self.assertRaises(Unknown):
            recover(s,t,expected_source=digest(s),budget=1)

    def test_free_and_zero(self):
        s,t = tiny()
        s["input"]=[0,1,"any","zero"]
        s["outputs"][0]["slots"]=[0,"zero","zero","zero"]
        t.update(width=4,ops=[["rotate",0,1],["add",0,1],["mask",2,[1,0,0,0]]],outputs=[3])
        recover(s,t,expected_source=digest(s))
        t["ops"][-1][-1][2]=1
        with self.assertRaises(NoWitness):
            recover(s,t,expected_source=digest(s))

    def test_batch(self):
        s,t = tiny()
        s["batch"],s["input"]=2,[0,1,2,3]
        s["outputs"][0]["slots"]=[0,1,0,1]
        t.update(width=4,ops=[["rotate",0,2],["add",0,1]])
        recover(s,t,expected_source=digest(s))
        t["ops"][0][2]=1
        with self.assertRaises(NoWitness):
            recover(s,t,expected_source=digest(s))

    def test_two_equal_weights(self):
        s,t = tiny()
        s["nodes"] = [dict(op="linear",args=[0],weights=[[3,0],[0,3]])]
        s["outputs"]=[dict(node=1,slots=[0,1])]
        t.update(ops=[["mul",0,[3,3]]],outputs=[1])
        r,_=recover(s,t,expected_source=digest(s))
        tags=r["proof"]["blocks"][0]["tags"]
        self.assertEqual(tags,[[1,4]])
        tags[0].reverse()
        r["ids"][-1]=digest(r["proof"])
        with self.assertRaises(ValueError):
            replay(s,t,r,expected_source=digest(s))

    def test_nonbinary_sum(self):
        s,t = tiny()
        s["nodes"][-1]=dict(op="add",args=[1,1])
        t["ops"].append(["add",2,2])
        t["outputs"]=[3]
        with self.assertRaises(Unknown):
            recover(s,t,mode="collapse",expected_source=digest(s))
        self.assertEqual(recover(s,t,expected_source=digest(s))[1].method,"blocks")

    def test_ledger(self):
        folder = Path("results/phase35")
        records=load(folder/"receipts.json")
        self.assertEqual(len(records),127)
        for _,key,c,_ in cases():
            if c:
                s,t,_=c
                replay(s,t,records[key],expected_source=digest(s))
        with (folder/"edits.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),534)
        self.assertFalse(any(r["changed"]=="True" and r["status"]=="accepted" for r in rows))
