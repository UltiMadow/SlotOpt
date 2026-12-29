import csv
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from benchmarks.audit import audit_stacked, records
from benchmarks.stacked import plans
from slotopt.ckks import Client
from slotopt.compiler import Layout
from slotopt.stacked import compile_stacked
from slotopt.verify import verify


class TestStacked(unittest.TestCase):
    def test_exact_and_counts(self):
        for n, batch, periods in ((3, 1, 4), (4, 2, 8), (8, 3, 4)):
            shape = Layout(n, batch, n*batch*periods)
            w = np.arange(3*n*n).reshape(3, n, n) - n
            for b in range(1, n+1):
                graph = compile_stacked(w, shape, b)
                self.assertIsNone(verify(graph, w, shape))
                counts = graph.counts()
                self.assertEqual((counts.rotations, counts.masks, counts.products,
                                  counts.additions, counts.depth),
                                 (b-1+(n-1)//b+5, 3, n, n+4, 2))

    def test_mask_damage(self):
        shape = Layout(4, 2, 32)
        w = np.arange(1, 49).reshape(3, 4, 4)
        graph = compile_stacked(w, shape, 3)
        ops = list(graph.ops)
        mask = [i for i, op in enumerate(ops) if op.kind == "mask"][1]
        values = list(ops[mask].weights)
        values[-1] = 0
        ops[mask] = replace(ops[mask], weights=tuple(values))
        witness = verify(replace(graph, ops=tuple(ops)), w, shape)
        self.assertEqual((witness.projection, witness.token), (1, 1))

    def test_encrypted_boundary(self):
        shape = Layout(8, 2, 64)
        w = np.arange(3*8*8).reshape(3, 8, 8)/100
        graph = compile_stacked(w, shape, 3)
        client = Client(64, depth=2)
        run = client.prepare(graph)
        for i in (0, 7):
            x = np.zeros((8, 2))
            x[i] = [2, -3]
            outputs = run(client.encrypt(shape.pack(x)), hoist=True)
            self.assertEqual({ct.GetLevel() for ct in outputs}, {2})
            np.testing.assert_allclose([client.decode(ct) for ct in outputs],
                                       shape.expected(w @ x), rtol=0, atol=1e-6)

    def test_scope(self):
        w = np.ones((3, 4, 4))
        for shape in (Layout(4, 2, 16), Layout(4, 2, 32, 2)):
            with self.assertRaises(ValueError):
                compile_stacked(w, shape, 3)
        for m in (0, 5):
            with self.assertRaises(ValueError):
                compile_stacked(np.ones((m, 4, 4)), Layout(4, 2, 32), 3)
        self.assertEqual(len(set(plans("bert"))), 4)

    def test_replay_and_wrong_contract(self):
        root = Path(__file__).resolve().parents[1] / "results"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out / "phase13"
            shutil.copytree(root / "phase13", source)
            audit_stacked(source, out)
            self.assertEqual((out / "stacked.csv").read_bytes(),
                             (root / "report/stacked.csv").read_bytes())
            path = source / "bert.csv"
            data = records(path)
            for field, value in [("masks", 0), ("output_level", 1), ("stacked", 0)]:
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=data[0])
                    writer.writeheader()
                    for row in data:
                        writer.writerow(dict(row, **{field: value}) if row["stacked"] == "1" else row)
                with self.assertRaises(ValueError):
                    audit_stacked(source, out)
