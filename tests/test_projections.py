import csv
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from benchmarks import projections
from benchmarks.audit import audit_projections, operation_counts, records
from benchmarks.stacked import Stacked, compile_plan
from slotopt.compiler import Layout, compile_projections
from slotopt.routing import verify_routes, weight_labels
from slotopt.verify import verify


class TestProjections(unittest.TestCase):
    def test_all_counts_and_projection_maps(self):
        n, batch, slots = 8, 2, 128
        boundary = Layout(n, batch, slots)
        rng = np.random.default_rng(977)
        for m in range(1, 5):
            w = rng.integers(-4, 5, (m, n, n))
            plans = [Stacked(1, b) for b in range(1, n+1)]
            plans.extend(replace(projections.CASES[0], b=b) for b in (1, 2))
            for plan in plans:
                layout = Layout(n, batch, slots, plan.r)
                graph = compile_plan(w, layout, plan)
                labelled = compile_plan(weight_labels(n, m), layout, plan)
                self.assertIsNone(verify(graph, w, boundary))
                routes = verify_routes(labelled, boundary, concrete=graph, weights=w)
                self.assertEqual(routes.terms, m*slots*n)
                counts, offsets, _ = operation_counts(n, batch, slots, plan, m)
                actual = graph.counts()
                self.assertEqual(set(actual.offsets), set(offsets))
                for field in ("rotations", "masks", "products", "additions"):
                    self.assertEqual(getattr(actual, field), counts[field])
                self.assertEqual(actual.depth, 2 if plan.shifted or m > 1 else 1)
                if m == 1 and not plan.shifted:
                    self.assertEqual(graph, compile_projections(w, layout, plan.b))

    def test_fixtures_and_invalid_inputs(self):
        for seed in (941, 947):
            all_w, x, _ = projections.fixture(seed, 4)
            for m in (1, 2, 3):
                w, features, meta = projections.fixture(seed, m)
                np.testing.assert_array_equal(w, all_w[:m])
                np.testing.assert_array_equal(features, x)
                self.assertEqual(meta["prefix"], m)
        with self.assertRaises(ValueError):
            projections.fixture(941, 5)
        with self.assertRaises(ValueError):
            operation_counts(128, 8, 4096, Stacked(1, 11), 0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                projections.run(Path(tmp))

    def test_projection_audit(self):
        root = Path(__file__).resolve().parents[1] / "results"
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            source = dest / "phase16"
            shutil.copytree(root / "phase16", source)
            audit_projections(source, dest)
            self.assertEqual((dest / "projections.csv").read_bytes(),
                             (root / "report/projections.csv").read_bytes())
            path = source / "seed941-m4.csv"
            original = path.read_bytes()
            data = records(path)
            for key, wrong in (("products", 96), ("masks", 3), ("output_level", 1),
                               ("projections", 3), ("position", 5), ("max_abs_error", 0.01)):
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=data[0])
                    writer.writeheader()
                    writer.writerow(dict(data[0], **{key: wrong}))
                    writer.writerows(data[1:])
                with self.assertRaises(ValueError):
                    audit_projections(source, dest)
            path.write_bytes(original)
            spec = source / "design.json"
            design = json.loads(spec.read_text())
            design["studies"][0]["plans"][0]["terms"] -= 1
            spec.write_text(json.dumps(design))
            with self.assertRaisesRegex(ValueError, "coverage"):
                audit_projections(source, dest)
