import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from benchmarks.audit import audit, audit_file, records
from benchmarks.bert import PLANS, embeddings, load_fixture
from benchmarks.budget import validate_storage
from benchmarks.hoist import CASES
from benchmarks.run import PILOT


ROOT = Path(__file__).resolve().parents[1] / "results"


class TestMeasurements(unittest.TestCase):
    def test_storage_matching(self):
        rows = records(ROOT / "phase8/storage.csv")
        meta = {1: json.loads((ROOT / "phase2/pilot.json").read_text()),
                2: json.loads((ROOT / "phase7/bert.json").read_text())}
        paired = audit_file(ROOT / "phase7/bert.csv", CASES, compare_hoisting=True)
        timing = {1: audit_file(ROOT / "phase2/pilot.csv", PILOT),
                  2: {p: paired[p, True] for p in CASES}}
        self.assertEqual(len(validate_storage(rows, meta, timing)), 7)
        for damaged in [rows[:-1], rows + rows[:1], [dict(rows[0], b=13), *rows[1:]],
                        [dict(rows[0], rotation_key_bytes=1), *rows[1:]]]:
            with self.assertRaises(ValueError):
                validate_storage(damaged, meta, timing)

    def test_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            audit(ROOT, output)
            self.assertEqual(len((output / "summary.csv").read_text().splitlines()), 81)
            self.assertEqual(ElementTree.parse(output / "bert.svg").getroot().tag,
                             "{http://www.w3.org/2000/svg}svg")
            self.assertEqual((output / "bert.svg").read_bytes(), (ROOT / "report/bert.svg").read_bytes())
            self.assertEqual((output / "gather.csv").read_bytes(), (ROOT / "report/gather.csv").read_bytes())
            self.assertEqual((output / "hoist.csv").read_bytes(), (ROOT / "report/hoist.csv").read_bytes())
            for name in ("storage.csv", "storage.svg", "tiles.csv"):
                self.assertEqual((output / name).read_bytes(), (ROOT / "report" / name).read_bytes())
            self.assertEqual(ElementTree.parse(output / "storage.svg").getroot().tag,
                             "{http://www.w3.org/2000/svg}svg")

    def test_reject_hoisting_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bert.csv"
            original = ROOT / "phase7/bert.csv"
            path.with_suffix(".json").write_bytes(original.with_suffix(".json").read_bytes())
            rows = original.read_text().splitlines()
            index = rows[0].split(",").index("fast_rotations")
            data = rows[1].split(",")
            data[index] = "999"
            rows[1] = ",".join(data)
            path.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError, "operation count"):
                audit_file(path, CASES, compare_hoisting=True)

    def test_damaged_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bert.csv"
            original = ROOT / "phase5/bert.csv"
            path.with_suffix(".json").write_bytes(original.with_suffix(".json").read_bytes())
            rows = original.read_text().splitlines()
            for changes in (rows[:-1], rows + rows[1:2]):
                path.write_text("\n".join(changes))
                with self.assertRaises(ValueError):
                    audit_file(path, PLANS)

    def test_embedding_layer_normalization(self):
        x = np.array([[-3., -1., 1., 3.], [2., 2., 4., 4.]])
        computed = embeddings(x, np.zeros_like(x), 7., 2., 3.)
        expected = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
        np.testing.assert_allclose(computed.T, 2*expected + 3, atol=1e-10)

    def test_reject_wrong_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unrelated"
            path.write_bytes(b"not a model")
            with self.assertRaises(ValueError):
                load_fixture(path)
