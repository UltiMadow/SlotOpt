"""Exercise the checked boundary with actual OpenFHE ciphertexts and injected faults."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.validation import hand
from examples.validation_cases import ffn, single, write_case
from slotopt.bridge import VerifiedPlan
from slotopt.ckks import Client
from slotopt.execute import check_final, main, trace_record
from slotopt.execution import CheckedRunner


class CheckedExecutionTests(unittest.TestCase):
    def setUp(self):
        self.plan = VerifiedPlan.from_case(hand())
        self.client = Client(4, 3)
        self.x = [[2], [1]]

    def encrypted(self):
        return self.client.encrypt(self.plan.pack(self.x))

    def test_hand_trace_keys_and_final_decryption_only(self):
        linear = VerifiedPlan.from_case(single(np.eye(2), 1, 1))
        CheckedRunner(linear, self.client)
        self.assertFalse(self.client.mult_ready)
        runner = CheckedRunner(self.plan, self.client)
        self.assertTrue(self.client.mult_ready)
        self.assertEqual(self.client.offsets, {1})
        ct = self.encrypted()
        with patch.object(self.client, "decode", wraps=self.client.decode) as decode:
            run = runner(ct)
            decode.assert_not_called()
            check_final(self.client, run, self.plan.reference(self.x))
            self.assertEqual(decode.call_count, 1)
        self.assertEqual(run.ids, self.plan.ids)
        self.assertEqual(run.registers, (8,))
        self.assertEqual([run.steps[j].level for j in (0, *self.plan.ends)], [0, 1, 2, 3])
        self.assertEqual(run.steps[5].args, (4,))
        self.assertEqual(run.steps[5].op, "square")
        for step, op in zip(run.steps[1:], self.plan.graph.ops, strict=True):
            self.assertEqual((step.op, step.args, step.shift), (op.kind, op.args, op.shift))
        with self.assertRaisesRegex(ValueError, "different snapshot"):
            trace_record(linear, run)
        with self.assertRaisesRegex(ValueError, "absolute error"):
            check_final(self.client, run, (np.zeros(4),))

    def test_key_width_depth_and_input_level(self):
        with self.assertRaises(TypeError):
            CheckedRunner(self.plan.graph, self.client)
        for width, depth in ((4, 2), (8, 3)):
            client = Client(width, depth)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                CheckedRunner(self.plan, client)
            self.assertFalse(client.mult_ready)
            self.assertEqual(client.offsets, set())
        runner = CheckedRunner(self.plan, self.client)
        foreign = Client(4, 3)
        with self.assertRaisesRegex(ValueError, "wrong CKKS"):
            runner(foreign.encrypt([2, 1, 2, 1]))
        with self.assertRaisesRegex(ValueError, "level"):
            runner(self.client.cc.EvalSquare(self.encrypted()))
        changed = self.encrypted()
        changed.SetScalingFactor(changed.GetScalingFactor()*2)
        with self.assertRaisesRegex(ValueError, "scale"):
            runner(changed)

    def test_numerical_check_is_separate_from_dispatch(self):
        runner = CheckedRunner(self.plan, self.client)
        # The trusted implementation itself is outside the structural proof.
        # A faulty adapter can preserve all metadata while computing a wrong result.
        with patch.object(self.client.evaluator, "rotate", side_effect=lambda x, k: x):
            run = runner(self.encrypted(), hoist=False)
        with self.assertRaisesRegex(ValueError, "absolute error"):
            check_final(self.client, run, self.plan.reference(self.x))

    def test_checked_cli_rejects_before_key_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_case(Path(directory)/"files", hand())
            argv = ["execute", *map(str, paths)]
            with patch("slotopt.execute.Client") as client, patch("builtins.print") as log:
                with patch("sys.argv", argv + ["--budget", "1"]):
                    self.assertEqual(main(), 1)
                    self.assertIn("UNKNOWN", log.call_args.args[0])
                paths[2].write_text("{}", encoding="utf-8")
                with patch("sys.argv", argv):
                    self.assertEqual(main(), 1)
                    self.assertIn("REJECT", log.call_args.args[0])
                client.assert_not_called()

    def test_file_replacement_does_not_change_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_case(Path(directory)/"files", hand())
            plan = VerifiedPlan.from_files(*paths)
            broken = hand()[1]
            broken["ops"][2][2][0] = 42
            paths[1].write_text(json.dumps(broken), encoding="utf-8")
            runner = CheckedRunner(plan, self.client)
            run = runner(self.encrypted())
            check_final(self.client, run, self.plan.reference(self.x))
            with self.assertRaisesRegex(ValueError, "REJECT"):
                VerifiedPlan.from_files(*paths)

    def test_interpreter_program_and_constant_substitution(self):
        runner = CheckedRunner(self.plan, self.client)
        constants = list(runner._runner.constants)
        constants[1], constants[2] = constants[2], constants[1]
        with patch.object(runner._runner, "constants", tuple(constants)):
            with self.assertRaisesRegex(ValueError, "wrong encoded plaintext"):
                runner(self.encrypted())
        with patch.object(runner._runner, "program", VerifiedPlan.from_case(hand()).graph):
            with self.assertRaisesRegex(ValueError, "prepared program changed"):
                runner(self.encrypted())

    def test_incorrect_dispatch_and_missing_suffix(self):
        runner = CheckedRunner(self.plan, self.client)
        ct = self.encrypted()

        def wrong_source(x, backend, fast):
            y = backend.rotate(x, 1)
            backend.mul(y, runner._runner.constants[1])

        def wrong_fast(x, backend, fast):
            y = backend.rotate(x, 1)
            backend.fast_rotate(y, 1, backend.precompute(x))

        for attack, why in ((lambda x, b, h: (x,), "incomplete execution"),
                            (lambda x, b, h: b.rotate(x, 3), "unexpected dispatch"),
                            (lambda x, b, h: b.square(x), "unexpected dispatch"),
                            (wrong_source, "unexpected dispatch"),
                            (wrong_fast, "another source")):
            with patch.object(runner._runner, "_run", attack):
                with self.assertRaisesRegex(ValueError, why):
                    runner(ct)

    def test_fork_misordered_return(self):
        w = np.arange(1, 49).reshape(12, 4)/50
        plan = VerifiedPlan.from_case(ffn(w, -w.T, 2, 3, residual=True, fork=True))
        c = Client(32, 4)
        runner = CheckedRunner(plan, c)
        x = np.random.default_rng(0).uniform(-0.1, 0.1, plan.shape)
        ct = c.encrypt(plan.pack(x))
        result = runner(ct)
        self.assertEqual(len(result.outputs), 2)
        self.assertTrue(any(s.fast for s in result.steps))
        self.assertEqual([v.GetLevel() for v in result.outputs], [3, 4])
        check_final(c, result, plan.reference(x))
        call = runner._runner._run
        with patch.object(runner._runner, "_run", lambda *a: call(*a)[::-1]):
            with self.assertRaisesRegex(ValueError, "output registers"):
                runner(ct)

    def test_real_split_and_packed(self):
        rng = np.random.default_rng(190)
        c = Client(64, 4)
        for blocks in (3, 4):
            w = rng.uniform(-1, 1, (blocks*8, 8))
            u = rng.uniform(-1, 1, (8, blocks*8))
            x = rng.uniform(-0.1, 0.1, (8, 2))
            ct = c.encrypt(np.tile(x.ravel(), 4))
            ref = (np.tile((u @ ((w @ x)**2)).ravel(), 4),)
            for split in (False, True):
                plan = VerifiedPlan.from_case(ffn(w, u, 2, 3, split=split))
                runner = CheckedRunner(plan, c)
                for fast in (False, True):
                    result = runner(ct, hoist=fast)
                    check_final(c, result, ref)
                    self.assertEqual(result.steps[-1].level, 4 if split else 3)
                    self.assertEqual(any(step.fast for step in result.steps), fast)
