"""Phase 27 regression checks. No external compiler, new ciphertexts or timing thresholds."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from benchmarks.phase26.study import edits
from benchmarks.phase27.analysis import break_even, deletion_oracle, paired, pairs, verdict
from benchmarks.phase27.audit import attempts, evidence, judge, oracle, overlap
from benchmarks.phase27.capture import reference
from benchmarks.phase27.design import DATA, H, P, file_id, frame, lock, save, spellings
from benchmarks.phase27.figures import chart, components
from benchmarks.phase27.online import SELECTED
from benchmarks.phase27.planning import isolated
from benchmarks.phase27.report import collect, deployments, read
from benchmarks.phase27.setup import service_costs
from benchmarks.polynomials import source_maps, target_maps
from slotopt.bridge import VerifiedPlan
from slotopt.replay import load

FIRST = DATA/"first"
SECOND = DATA/"repeat"
ANALYSIS = DATA/"analysis"
RECORDS = load(FIRST/"selection.json")["selection"]


class HeldTests(unittest.TestCase):
    def test_pre_run_inputs(self):
        self.assertEqual(lock(), load(DATA/"lock.json"))
        self.assertEqual(Counter(r["template"] for r in frame()), dict.fromkeys(P["templates"], 14))
        self.assertEqual(sum(len(spellings(r)) for r in frame()), 64)

    def test_formulas(self):
        x = np.arange(16).reshape(4,2,2)
        h = x[:,0]+x[:,1]
        self.assertTrue(np.array_equal(reference("square_strided_slice", x), h[[0,2]]**2))
        r = h+h**2
        self.assertTrue(np.array_equal(reference("residual_two_slices", x), r[:2]+r[2:]))
        with self.assertRaises(ValueError):
            reference("square_slice", x)

    def test_overlap(self):
        for row in frame():
            redundant = row["template"].startswith("square") and row["n"] == 2*row["g"]
            self.assertEqual(overlap(row)[1], ["square_slice"] if redundant else [])

    def test_selection_precedes_judgment(self):
        forms = Counter()
        for row, log in attempts(FIRST):
            name = row["id"]
            first = next((a for a in log if a.get("imported")), None)
            if first is None:
                self.assertNotIn(name, RECORDS)
                self.assertEqual((row["n"]//row["g"], row["batch"]), (2, 1))
                self.assertTrue(all(a["stage"] in ("lower", "layout") for a in log))
                continue
            forms[first["form"]] += 1
            case = evidence(row, first)
            self.assertEqual(source_maps(case[0]), oracle(row, first["output"]))
            self.assertEqual(list(VerifiedPlan.from_case(case).ids), RECORDS[name]["policies"]["seed"]["ids"])
        self.assertEqual(forms, {"original":7, "split-index":15, "integer-index":2})

    def test_preserved_audit(self):
        for filename in ("selection.json","coverage.csv","audit.json","mutations.csv",
                         "attempts.jsonl","capture.json"):
            self.assertEqual(file_id(FIRST/filename), file_id(SECOND/filename))
        self.assertEqual(file_id(FIRST/"selection.json"), SELECTED)
        self.assertEqual(len(RECORDS), 24)
        self.assertEqual(load(FIRST/"audit.json")["unsafe"], [])

    def test_corrupt_capture_refused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root/"capture.json", load(FIRST/"capture.json"))
            (root/"attempts.jsonl").write_bytes((FIRST/"attempts.jsonl").read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "capture mismatch"):
                list(attempts(root))

    def test_exact_all_programs_and_cuts(self):
        for record in RECORDS.values():
            self.assertFalse(record["truncated"] or record["failures"] or record["probes"])
            self.assertEqual(len(record["pool"]), 2)
            for entry in record["pool"]:
                src, graph, witness = entry["case"]
                self.assertEqual(target_maps(src, graph), source_maps(src))
                self.assertNotIn("any", witness["blocks"][-1]["slots"])
                for strategy in ("paths", "memo"):
                    p = VerifiedPlan.from_case(entry["case"], strategy=strategy)
                    self.assertEqual(list(p.ids), entry["ids"])

    def test_recompute_mutations(self):
        observed, unsafe = Counter(), []
        for name, rec in RECORDS.items():
            case = rec["pool"][0]["case"]
            want = source_maps(case[0])
            for label, _, changed in edits(case):
                v = judge(changed, want, unsafe, name)
                expected = ("EQUAL","ACCEPT","ACCEPT") if label == "swap" else ("CHANGED","REJECT","REJECT")
                self.assertEqual((v["effect"], v["paths"], v["memo"]), expected)
                observed[label] += 1
        self.assertEqual(unsafe, [])
        self.assertEqual(observed, dict.fromkeys(("add","swap","rotate","mask","square"), 24))

    def test_single_policy_replay(self):
        for record in RECORDS.values():
            for k, choice in record["policies"].items():
                ids, costs = isolated(tuple(record["pool"][0]["case"]), k)
                self.assertEqual(list(ids), choice["ids"])
                self.assertEqual(costs["total_ns"], costs["search_ns"]+costs["verify_bind_ns"])
                self.assertEqual(costs["checks"], 1+len(choice["edits"]))

    def test_complete_bounded_space(self):
        rows = [deletion_oracle(k, v) for k,v in RECORDS.items()]
        self.assertEqual(sum(r["subsets"] for r in rows), 716)
        self.assertTrue(all(r["equivalent"] == 2 and r["J_is_minimum"] for r in rows))


class PairedTests(unittest.TestCase):
    def test_bad_pairs(self):
        a = dict(program="a", elapsed_ns=9, position=1, input_id="x", pair=0, max_abs=0)
        b = dict(a, program="b", elapsed_ns=4, position=0)
        ids = {"a","b"}
        self.assertEqual(pairs([a,b], ids, range(1))[0], {"a":[9], "b":[4]})
        for changed in [dict(input_id="z"), dict(position=1), dict(program="a"),
                        dict(elapsed_ns=0), dict(max_abs=float("nan")), dict(max_abs=1e-3)]:
            with self.assertRaises(ValueError):
                pairs([a,dict(b, **changed)], ids, range(1))
        for rows in ([a], [a,b,a]):
            with self.assertRaises(ValueError):
                pairs(rows, ids, range(1))

    def test_paired_not_marginal(self):
        a = [1,11,12]*5
        b = [12,1,2]*5
        self.assertEqual(paired(a, b, 3)[0], 10)
        self.assertEqual(paired(a, [v+4 for v in a], 3), (-4,-4,-4))
        self.assertEqual(paired(b, b, 7), (0,0,0))
        with self.assertRaises(ValueError):
            paired(a[:-1], b[:-1], 3)

    def test_decision_boundary(self):
        wins, losses, zero = (2,1,5), (-4,-5,-2), (0,0,0)
        self.assertEqual(verdict(True, [zero,zero]), "identical")
        self.assertEqual(verdict(False, [wins,wins]), "win")
        self.assertEqual(verdict(False, [losses,losses]), "loss")
        for right in [zero,losses,(1,0,4)]:
            self.assertEqual(verdict(False, [wins,right]), "uncertain")
        for data in ([zero], [wins,zero]):
            with self.assertRaises(ValueError):
                verdict(True, data)

    def test_amortization(self):
        self.assertEqual(break_even(11, 5), 3)
        self.assertEqual(break_even(10, 5), 2)
        self.assertEqual(break_even(-10, 5), 1)
        for k in (0,-1):
            self.assertIsNone(break_even(-10, k))

    def test_complete_runs_and_costs(self):
        both = [collect(path, i, RECORDS) for i, path in enumerate((FIRST, SECOND))]
        for name, rec in RECORDS.items():
            self.assertEqual(both[0][name]["inputs"], both[1][name]["inputs"])
            for i, run in enumerate(both):
                costs = deployments(name, i, run[name], rec)
                self.assertEqual(len(costs), 8)
                self.assertEqual({costs[k]["program"] for k in ("A","F","J","P")}, {costs["J"]["program"]})
                self.assertEqual(costs["J"]["depth"], costs["seed"]["depth"]-1)
                self.assertEqual(costs["J"]["masks"], costs["seed"]["masks"]-1)
                self.assertEqual(costs["F"]["online_ns"], costs["J"]["online_ns"])
                for r in costs.values():
                    setup = sum(r[k+"_ns"] for k in ("compile","import","evidence","context_pair",
                                                    "eval_keys","planning","prepare"))
                    self.assertEqual(setup, r["setup_ns"])
                    for n in P["amortize"]:
                        self.assertEqual(setup+n*r["online_ns"], r[f"R{n}_ns"])

    def test_chart(self):
        graphic = chart(read(ANALYSIS/"paired.csv"))
        self.assertEqual(graphic, (DATA/"figures/paired.svg").read_text())
        self.assertEqual(len(ET.fromstring(graphic).findall(".//{*}circle")), 48)

    def test_trace_matches_instructions(self):
        values = read(DATA/"trace.csv")
        self.assertEqual(len(components(values, RECORDS)), 24)
        with self.assertRaises(ValueError):
            components(values[1:], RECORDS)

    def test_depth_separate(self):
        traces = []
        for i in range(H["repeats"]):
            samples = read(DATA/f"depth/samples-{i}.csv")
            traces.append(samples)
            self.assertEqual(len(samples), 24*3*H["paired_rounds"])
            for name in RECORDS:
                data = [v for v in samples if v["name"] == name]
                pairs(data, ("seed3","J3","J2"), range(H["paired_rounds"]))
        for a, b in zip(traces[0], traces[1], strict=True):
            self.assertEqual((a["pair"], a["name"], a["input_id"]),
                             (b["pair"], b["name"], b["input_id"]))

    def test_depth_summary_and_service_costs(self):
        service = DATA/"service"
        rows = list(service_costs(service, ANALYSIS, DATA/"depth"))
        self.assertEqual(len(rows), 48)
        for row in rows:
            self.assertEqual(row["cold_extra_ns"], row["J_setup_ns"]-row["seed_setup_ns"])
            self.assertLess(row["switch_ns"], row["J_setup_ns"])
            self.assertEqual(row["switch_R"], break_even(row["switch_ns"], row["saving_ns"]))
            if row["switch_R_lower"] is not None:
                self.assertGreaterEqual(row["switch_R_lower"], row["switch_R"])
        self.assertEqual([{k:str(v) if v is not None else "" for k,v in r.items()} for r in rows],
                         read(service/"service.csv"))


if __name__ == "__main__":
    unittest.main()
