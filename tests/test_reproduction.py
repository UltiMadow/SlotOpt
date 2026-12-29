from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.compare import compare
from benchmarks.reproduce import commands, require_studies, run
from benchmarks.verify import audit_probes


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results"
REPLAY = ROOT / "replications/phase14"


class TestReproduction(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))

    def test_order_and_model(self):
        dest, model = Path("artifacts/custom"), Path("artifacts/new weights.safetensors")
        jobs = list(commands(dest, model))
        self.assertEqual(len(jobs), 22)
        self.assertEqual(jobs[-3][3:5], ["benchmarks.routes", "--controls"])
        self.assertEqual(jobs[-2][3], "benchmarks.projections")
        self.assertEqual(jobs[-1][3], "benchmarks.audit")
        targets = {Path(cmd[-1]).relative_to(dest).parts[0] for cmd in jobs}
        self.assertEqual(targets, {"report", "phase15", "phase16"} | {f"phase{i}" for i in range(2, 14)})
        for cmd in jobs:
            if cmd[3].split(".")[-1] in ("bert", "gather", "hoist", "storage", "tiles",
                                         "joint", "routes", "stacked"):
                self.assertEqual(cmd[cmd.index("--model")+1], str(model.resolve()))

    def test_existing_incomplete_or_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "model.safetensors"
            fake.write_bytes(b"invalid")
            with self.assertRaises(FileExistsError):
                run(root, fake)
            with self.assertRaisesRegex(ValueError, "digest"):
                run(root / "fresh", fake)
            self.assertFalse((root / "fresh").exists())
            with self.assertRaisesRegex(ValueError, "missing studies"):
                require_studies(root)
        require_studies(REPLAY)
        with self.assertRaisesRegex(ValueError, "phase15.*phase16"):
            require_studies(REPLAY, supplements=True)
        require_studies(REFERENCE, supplements=True)

    def test_worker_failure_stops_the_driver(self):
        with tempfile.TemporaryDirectory() as tmp, patch("benchmarks.bert.load_fixture"), \
                patch("benchmarks.reproduce.subprocess.run") as execute:
            execute.side_effect = subprocess.CalledProcessError(1, "example")
            with self.assertRaises(subprocess.CalledProcessError):
                run(Path(tmp) / "new", Path("model"))
            self.assertEqual(execute.call_count, 1)
            self.assertTrue(execute.call_args.kwargs["check"])
            self.assertEqual(execute.call_args.kwargs["env"]["OMP_NUM_THREADS"], "1")

    def test_negative_control_integrity(self):
        source = REFERENCE / "phase3/verification.json"
        audit_probes(source)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "verification.json"
            for key in ("input", "expected_Q", "actual_Q"):
                data = json.loads(source.read_text())
                data["blocked_unmasked"]["encrypted_replay"][key][-1] += 1
                output.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    audit_probes(output)

    def test_clean_reproduction(self):
        expected = json.loads((REPLAY / "comparison.json").read_text())
        self.assertEqual(compare(REFERENCE, REPLAY), expected)

    def test_mismatched_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "copy"
            shutil.copytree(REPLAY, root)
            path = root / "phase13/bert.json"
            data = json.loads(path.read_text())
            data["python"] = "different"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "settings or plans"):
                compare(REFERENCE, root)
