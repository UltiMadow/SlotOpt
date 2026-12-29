import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from benchmarks.audit import audit_capacity, records
from benchmarks.capacity import manifest, select, workloads
from slotopt.compiler import Layout
from slotopt.runtime import Plain, Prepared
from slotopt.schedule import candidates, choose, compile_case, estimate


ROOT = Path(__file__).resolve().parents[1] / "results"


class TestCapacity(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(select(256, 32, 1), ("input_too_large", None))
        self.assertEqual(select(128, 32, 2), ("too_few_tiles", None))
        self.assertEqual(select(128, 3, 2), ("incomplete_period", None))
        self.assertEqual(select(6, 1, 4, slots=48), ("incomplete_period", None))
        self.assertEqual(select(128, 16, 2)[0], "feasible")
        self.assertEqual(select(128, 16, 4)[0], "too_few_tiles")
        for r in (0, 3, True, -1):
            with self.assertRaises(ValueError):
                select(8, 2, r)

    def test_predeclared_widths(self):
        groups = workloads(manifest())
        self.assertEqual(len(groups), 13)
        self.assertEqual(sum(map(len, groups.values())), 21)
        for (n, batch), plans in groups.items():
            self.assertEqual([p.r for p in plans], [r for r in (1, 2, 4) if n*batch*r <= 4096])
            for plan in plans:
                # Independent rotation formula. Among equally few calls,
                # fewer offsets wins, then the smallest b.
                q = n // plan.r
                optimum = min(range(1, q+1), key=lambda b: (
                    b-1 + 3*((q-1)//b), b-1 + (q-1)//b, b))
                self.assertEqual(plan.b, optimum)
        space = list(candidates(32, 32, 4096, fixed=True, shifted=True))
        costs = {p: estimate(32, 32, 4096, p) for p in space}
        picked = choose(space, costs, {}, model="rotations", max_depth=1)
        self.assertEqual(picked.r, 1)
        with self.assertRaises(ValueError):
            choose([p for p in space if p.shifted], costs, {}, model="rotations", max_depth=1)

    def test_boundary_lanes(self):
        # Last feature in the last token, plus a separate signed input in lane 0.
        n, batch = 32, 32
        w = np.arange(3*n*n).reshape(3, n, n) - 31
        x = np.zeros((n, batch), dtype=int)
        x[-1, -1], x[0, 0] = 1, -3
        packed = np.tile(x.flatten(), 4)
        expected = np.tile((w @ x).reshape(3, -1), (1, 4))
        for case in workloads(manifest())[n, batch]:
            graph = compile_case(w, Layout(n, batch, 4096, case.r), case)
            seen = Prepared(graph, Plain())(packed)
            np.testing.assert_array_equal(seen, expected)

    def test_unsupported_shapes_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "phase10"
            shutil.copytree(ROOT / "phase10", inputs)
            audit_capacity(inputs, root)
            summary = root / "capacity.csv"
            self.assertEqual(summary.read_bytes(), (ROOT / "report/capacity.csv").read_bytes())
            data = records(summary)
            self.assertEqual(len(data), 39)
            self.assertEqual(sum(bool(r["median_ms"]) for r in data), 21)
            self.assertTrue(all(not row["base_over_plan"] for row in data
                                if row["r"] == "1" or row["status"] != "feasible"))
            impossible = inputs / "n256-b32.csv"
            impossible.touch()
            with self.assertRaisesRegex(ValueError, "capacity files"):
                audit_capacity(inputs, root)
            impossible.unlink()
            path = inputs / "n32-b4.csv"
            rows = records(path)
            for key, bad in (("batch", "32"), ("hoist", "0"), ("output_level", "3")):
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows([dict(row, **{key: bad}) for row in rows])
                with self.assertRaises(ValueError):
                    audit_capacity(inputs, root)
            design = manifest()
            design["cells"][0]["plan"]["b"] += 1
            (inputs / "design.json").write_text(json.dumps(design))
            with self.assertRaisesRegex(ValueError, "capacity design"):
                audit_capacity(inputs, root)
