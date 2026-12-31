from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.phase36.export import source, target, factored, export
from benchmarks.phase36.run import compare
from benchmarks.polynomials import difference
from slotopt.contextual import digest
from slotopt.regions import NoWitness, recover


DATA = Path("results/phase36")


class IdealChecks(unittest.TestCase):
    def test_coverage(self):
        with (DATA/"checked.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["key"] for r in rows}),869)
        self.assertTrue(all(r["lean"]==r["expected"] for r in rows))
        counts=Counter((r["key"].split("/")[0],r["lean"]) for r in rows)
        for name,n in (("direct",127),("composition",99),("derived",99),("edit",126)):
            self.assertEqual(counts[name,"accept"],n)
        self.assertEqual(counts["edit","unequalForms"],408)
        self.assertEqual(counts["budget","unknown"],1)
        self.assertEqual(counts["shape","invalid"],1)

    def test_exact_job_hashes(self):
        # Exercise the exporter and comparison protocol without requiring Lean
        # on every Python test host. The release build also compiles and runs it.
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/"corpus"
            export(folder)
            with (DATA/"checked.csv").open() as f:
                text="".join(r["key"]+","+r["lean"]+"\n" for r in csv.DictReader(f))
            (folder/"observed.csv").write_text(text)
            compare(folder,root)
            for name in ("checked.csv","summary.csv"):
                self.assertEqual((DATA/name).read_bytes(),(root/name).read_bytes())
            for bad in (text.replace("accept","unknown",1),text.split("\n",1)[1],text+text):
                (folder/"observed.csv").write_text(bad)
                with self.assertRaises(ValueError):
                    compare(folder,root)
            (folder/"observed.csv").write_text(text)
            blob = folder/"input.jsonl"
            blob.write_bytes(b" "+blob.read_bytes())
            with self.assertRaises(ValueError):
                compare(folder,root)

    def test_scaled_sharing(self):
        s,t=factored()
        self.assertIsNone(difference(s,t))
        with self.assertRaises(NoWitness):
            recover(s,t,expected_source=digest(s))
        t["ops"][-1][2][1]=6
        self.assertEqual(difference(s,t),(1,1,(0,),14,12))

    def test_contract(self):
        s,t=factored()
        packed=dict(s,input=[0,0,"any","zero","any",1])
        empty=dict(width=6,ops=[],outputs=[0])
        self.assertEqual(target(packed,empty)["inputs"],[0,0,4,None,6,1])
        self.assertEqual(source(s)["outputs"],[[2,[0,1]],[3,[0,1]]])
        self.assertEqual(target(s,t)["outputs"],[[5,[0,1]],[6,[0,1]]])

    def test_axioms(self):
        text=(DATA/"axioms.txt").read_text()
        self.assertNotIn("sorryAx",text)
        self.assertNotIn("native_decide",text)
        for name in ("judge_sound","compose","transport","mixed_axes_witness"):
            self.assertIn(name,text)
