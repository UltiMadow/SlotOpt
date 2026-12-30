"""Checks for the transfer experiment, entry point and stability windows."""
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.phase28.calibrate import ROOT
from benchmarks.phase28.design import cases, checksum
from benchmarks.phase28.stability import FIRST, STOP, PANEL, describe, pick, window
from benchmarks.phase28.transfer import OUT, protocol, sources
from benchmarks.phase28.width_timing import summary
from benchmarks.polynomials import difference
from examples.contextual import deploy
from slotopt.bridge import VerifiedPlan
from slotopt.contextual import digest
from slotopt.replay import load


PRIMARY = load(ROOT/"selection.json")["cases"]
TRANSFER = load(OUT/"selection.json")
PRICES = load(ROOT/"calibration.json")["profiles"]


class PublicEntryTests(unittest.TestCase):
    def test_sibling_intervention(self):
        from benchmarks.phase28.sibling import DEST, summary as compare
        from collections import Counter
        import csv
        records = load(DEST/"selection.json")["cases"]
        self.assertEqual(len(records),10)
        rows = compare(records,DEST)
        with (DEST/"paired.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)),[{k:str(v) for k,v in r.items()} for r in rows])
        self.assertEqual(Counter(r["baseline"] for r in rows),{"plain3":15,"converted3":5})

    def test_sibling_snapshots(self):
        from benchmarks.phase28.sibling import DEST
        records = load(DEST/"selection.json")["cases"]
        for name,r in records.items():
            src = TRANSFER["cases"][name]["source"]
            self.assertEqual(src,r["source"])
            for key,meta in r["policies"].items():
                triple = r["artifacts"][meta["ids"][1]]
                p = VerifiedPlan.from_case(triple,expected_source=src)
                self.assertEqual(list(p.ids),meta["ids"])
                self.assertLessEqual(p.graph.counts().depth,meta["depth"])
                self.assertEqual(bool(p.graph.counts().masks),key=="converted3")

    def test_paired_figure(self):
        import xml.etree.ElementTree as ET
        from benchmarks.phase28.figure import render
        image = render()
        self.assertEqual(image,(ROOT/"analysis/savings.svg").read_text())
        self.assertEqual(len(ET.fromstring(image).findall(".//{*}circle")),22)

    def test_export_and_reread(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"demo"
            src = cases()["fork-b1"]
            record = deploy(src, PRICES, folder)
            plan = VerifiedPlan.from_files(*(folder/(name+".json")
                                           for name in ("source","program","witness")),
                                           expected_source=digest(src))
            self.assertEqual(record["program"],plan.program_id)
            self.assertEqual(record["program"],PRIMARY["fork-b1"]["policies"]["joint100"]["ids"][1])
            self.assertEqual(record["depth"],2)
            self.assertEqual(record["predicted_total_ns"],record["online_ns"]*100+record["setup_ns"])
            with self.assertRaises(FileExistsError):
                deploy(src,PRICES,folder)

    def test_fixed_and_online_only(self):
        with TemporaryDirectory() as tmp:
            m = deploy(cases()["fork-b1"], PRICES, Path(tmp)/"demo", fixed=4, online_only=True)
            self.assertEqual(m["depth"],4)
            self.assertEqual(m["setup_ns"],0)
            self.assertEqual(m["program"],PRIMARY["fork-b1"]["policies"]["fixed"]["ids"][1])

    def test_transfer_lock(self):
        self.assertEqual(checksum(OUT/"selection.json"), (OUT/"selected.sha256").read_text().strip())
        self.assertEqual(TRANSFER["protocol"], protocol())
        self.assertEqual(len(TRANSFER["cases"]),18)

    def test_sibling_pair(self):
        data = dict(sources())
        for name in data:
            if name.startswith("pinned"):
                a = data[name]
                b = data[name.replace("pinned","residual")]
                self.assertEqual(a["nodes"][:3],b["nodes"][:3])
                self.assertEqual(len(a["nodes"]),len(b["nodes"])+2)
                self.assertEqual(TRANSFER["cases"][name]["policies"]["shallow"]["depth"],3)
                self.assertEqual(TRANSFER["cases"][name.replace("pinned","residual")]["policies"]["shallow"]["depth"],2)

    def test_counterexample_semantics(self):
        # This is a regression for two distinct programs implementing the same contract.
        rec = TRANSFER["cases"]["residual-32-32"]
        shallow, joint = [rec["policies"][key] for key in ("shallow","joint")]
        self.assertLess(shallow["depth"],joint["depth"])
        self.assertLess(joint["masks"]+joint["products"],shallow["products"])
        for p in (shallow,joint):
            triple = rec["artifacts"][p["ids"][1]]
            self.assertEqual(list(VerifiedPlan.from_case(triple,expected_source=rec["source"]).ids),p["ids"])
            self.assertIsNone(difference(*triple[:2]))

    def test_repeat_summary(self):
        import csv
        rows = summary(TRANSFER["cases"],OUT)
        with (OUT/"paired.csv").open() as f:
            actual = list(csv.DictReader(f))
        self.assertEqual(actual,[{k:str(v) for k,v in r.items()} for r in rows])

    def test_time_windows(self):
        self.assertIsNone(window(FIRST-timedelta(seconds=1)))
        self.assertEqual(window(FIRST),1)
        self.assertEqual(window(FIRST+timedelta(minutes=30)),2)
        self.assertEqual(window(STOP-timedelta(seconds=1)),16)
        self.assertIsNone(window(STOP))
        self.assertIsNone(window(FIRST+timedelta(days=1)))

    def test_fixed_panel(self):
        all_cases = PRIMARY | TRANSFER["cases"]
        self.assertEqual(len(set(PANEL)),8)
        for name in PANEL:
            record = all_cases[name]
            profiles = PRICES+load(OUT/"calibration.json")["profiles"]
            ps = {(p["slots"],p["depth"]):p for p in profiles}
            chosen, scores = pick(record,ps)
            self.assertEqual(scores[chosen]["total"], min(t["total"] for t in scores.values()))

    def test_recompute_stability(self):
        rec = PRIMARY["fork-b1"]
        prices = {(p["slots"],p["depth"]):p for p in PRICES}
        chosen,_ = pick(rec,prices)
        sample = load(ROOT/"first/fork-b1.json")["samples"]
        row = describe("fork-b1",rec,chosen,sample,101)
        self.assertGreaterEqual(row["regret"],0)
        self.assertGreaterEqual(row["refreshed_regret"],0)
        with self.assertRaises(ValueError):
            describe("fork-b1",rec,chosen,sample[:-1],101)


if __name__ == "__main__":
    unittest.main()
