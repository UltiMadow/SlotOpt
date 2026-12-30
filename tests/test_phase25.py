"""Search, binding, demand and ablation controls for Phase 25."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.phase24.cases import (WEIGHTED, branch, consecutive, legacy,
                                      square, upstream)
from benchmarks.phase25.cases import CONFIG, fork256, reordered
from benchmarks.phase25.smoke import pairs
from benchmarks.phase25.study import study
from benchmarks.polynomials import difference, target_maps
from slotopt.bridge import VerifiedPlan
from slotopt.demand import remove_unobserved_mask, slot_demand
from slotopt.ir import Builder, Op, Program
from slotopt.partial_sums import combine, summaries
from slotopt.reductions import cost, document, dominates, search
from slotopt.replay import load


RESULTS = Path("results/phase25")
EXAMPLES = Path("examples/phase25")


def weighted_fold():
    src = dict(version=1, features=4, batch=1, input=[0, 1, 2, 3],
               nodes=[dict(op="linear", args=[0], weights=[[1, 1, 0, 0], [0, 0, 1, 1]]),
                      dict(op="linear", args=[1], weights=[[2, 0], [0, 3]])],
               outputs=[dict(node=2, slots=[0, "zero", 1, "zero"])])
    tape = [["rotate", 0, 1], ["add", 0, 1], ["mask", 2, [1, 0, 1, 0]],
            ["mul", 3, [2, 2, 3, 3]]]
    proof = dict(version=3, blocks=[
        dict(rule="sum", slots=[0, "zero", 1, "zero"], end=3, tags=[]),
        dict(rule="default", slots=[0, "zero", 1, "zero"], end=4, tags=[[1, 1, 4, 4]])])
    return src, dict(version=1, width=4, ops=tape, outputs=[4]), proof


class ReductionTests(unittest.TestCase):
    def test_original_tree_reproduces_hand_program(self):
        case = branch("strict")
        original = deepcopy(case)
        result = search(case)
        self.assertEqual(case, original)
        self.assertEqual(result.winners["J"].case, branch("shared"))
        self.assertEqual(result.winners["J"].origin, ("tree", 5, (4, 8, 16, 32)))
        self.assertEqual(result.winners["J"].cost, (2, 6, 1, 6, 0, 6))
        self.assertEqual(search(case, reuse="tree").winners["J"].case, branch("shared"))
        self.assertEqual(len(search(case, reuse="none").winners["J"].plan.graph.ops), 20)

    def test_changed_association_needs_semantics_with_two_orders(self):
        case = reordered()
        result = search(case)
        shared = result.winners["J"]
        self.assertEqual(shared.origin, ("cover", 11, (32,)))
        self.assertEqual(shared.edits, ((5, "demand"),))
        self.assertEqual(shared.plan.graph.outputs, (11, 14))
        self.assertEqual(shared.plan.graph.ops[11], Op("rotate", (10,), 32))
        self.assertEqual(len(search(case, reuse="tree").winners["J"].plan.graph.ops), 20)
        self.assertIsNone(difference(*shared.case[:2]))
        self.assertFalse(result.truncated)
        self.assertFalse(result.failures)

    def test_union_changes_only_after_consumer_rewrite(self):
        result = search(reordered())
        seed, strict = result.pools["S"][0].plan, result.winners["S"].plan
        self.assertEqual(slot_demand(seed.graph)[5], set(range(64)))
        self.assertEqual(slot_demand(strict.graph)[5], set(range(0, 64, 4)))
        with self.assertRaisesRegex(ValueError, "demanded slot 1"):
            remove_unobserved_mask(seed.graph, 5)
        self.assertEqual(remove_unobserved_mask(strict.graph, 5), result.winners["J"].plan.graph)
        self.assertEqual(len(result.winners["Z"].plan.graph.ops), 15)
        self.assertEqual(result.winners["F"].plan.ids, result.winners["J"].plan.ids)
        self.assertEqual(search(reordered(), coarse=True).winners["A"].cost, cost(strict.graph))

    def test_shared_registers_are_not_global_constants(self):
        case = reordered()
        # Insert a harmless extra mask before the branch. This shifts the cut,
        # the candidate register and every output, keeping source semantics.
        ops = case[1]["ops"]
        ops.insert(5, ["mask", 5, [1]*64])
        for op in ops[6:]:
            for j in range(1, 3 if op[0] == "add" else 2):
                if op[j] >= 5:
                    op[j] += 1
        for b in case[2]["blocks"]:
            b["end"] += 1
        case[1]["outputs"] = [13, 26]
        result = search(case)
        self.assertEqual(result.winners["S"].origin, ("cover", 12, (32,)))
        self.assertEqual(result.winners["J"].edits, ((5, "demand"), (5, "zero")))
        self.assertEqual(result.winners["J"].case, search(reordered()).winners["J"].case)

    def test_wider_fork_and_batch(self):
        w = search(fork256()).winners["J"]
        self.assertEqual(w.origin, ("tree", 7, (8, 16, 32, 64, 128)))
        self.assertEqual(w.plan.graph.outputs, (13, 18))
        self.assertIsNone(difference(*w.case[:2]))
        self.assertEqual(search(consecutive(batch=2)).winners["J"].case,
                         consecutive(batch=2, compact=True))

    def test_no_implicit_repair_or_unchecked_fallback(self):
        with self.assertRaisesRegex(ValueError, "reads ANY"):
            search(branch("unsafe"))
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            search(reordered(), work=1)
        with self.assertRaisesRegex(ValueError, "v3"):
            search(legacy_identity())
        for option in (dict(structures=0), dict(probes=False), dict(work=-1), dict(reuse="all")):
            with self.assertRaises(ValueError):
                search(reordered(), **option)

    def test_cutoffs_and_rejected_candidates(self):
        case = reordered()
        one = search(case, structures=1)
        self.assertTrue(one.truncated)
        self.assertEqual(one.winners["J"].case, case)
        capped = search(case, probes=2)
        self.assertTrue(capped.truncated)
        self.assertEqual(capped.probes.used, 2)
        self.assertEqual(len(capped.winners["J"].plan.graph.ops), 20)
        good = search(case).winners["S"].plan.graph
        bad = Program(64, good.ops[:-3]+(Op("rotate", (11,), 31),)+good.ops[-2:], good.outputs)
        with patch("slotopt.reductions.propose", return_value=[("bad", 11, (31,), bad)]):
            result = search(case)
        self.assertEqual(result.failures[0]["status"], "REJECT")
        self.assertEqual(result.winners["J"].case, case)

    def test_boundary_support_is_not_a_set_union(self):
        self.assertIsNone(combine(frozenset([2]), frozenset([2])))
        self.assertIsNone(combine(None, frozenset()))
        self.assertEqual(combine(frozenset([2]), frozenset([3])), {2, 3})
        b = Builder(4)
        pairs = b.add(0, b.rotate(0, 1))
        g = b.finish(b.mul(pairs, [1, 0, 1, 1], mask=True))
        table = summaries(g, 0, [0, 0, "any", "zero"], 3)
        self.assertEqual(table[3], [None, frozenset(), None, frozenset([0])])

    def test_budget_exhausted_proposal_keeps_a_bound_seed(self):
        case = reordered()
        seed = VerifiedPlan.from_case(case)
        g = seed.graph
        extra = Op("mask", (len(g.ops),), weights=(1,)*g.width)
        oversized = Program(g.width, g.ops+(extra,), (g.outputs[0], len(g.ops)+1))
        with patch("slotopt.reductions.propose", return_value=[("extra", 0, (), oversized)]):
            result = search(case, work=seed.work)
        self.assertEqual(result.failures[0]["status"], "UNKNOWN")
        self.assertEqual(result.winners["J"].plan.ids, seed.ids)

    def test_fold_regenerates_tags_and_rechecks_source(self):
        case = weighted_fold()
        w = search(case).winners
        self.assertEqual(w["A"].case, case)
        self.assertEqual(w["F"].case[1]["ops"][-1], ["mul", 2, [2, 0, 3, 0]])
        self.assertEqual(w["F"].case[2]["blocks"][1]["tags"], [[1, 0, 4, 0]])
        self.assertIsNone(difference(*w["J"].case[:2]))
        other = upstream()[WEIGHTED]
        self.assertEqual(search(other).winners["J"].case, other)

    def test_square_propagates_dirty_slots(self):
        self.assertEqual(search(square(True)).winners["J"].case, square(False))
        both = square(True, second=True)
        self.assertEqual(search(both).winners["A"].case, both)

    def test_dominance_is_not_lexicographic(self):
        self.assertFalse(dominates((1, 5), (2, 4)))
        self.assertFalse(dominates((2, 4), (2, 4)))
        self.assertTrue(dominates((2, 3), (2, 4)))

    def test_small_two_output_demand_against_exact_coefficients(self):
        # All pairs of 4-slot observation masks and three nonzero rotations.
        src = dict(features=4, batch=1, input=list(range(4)))
        for bits in range(256):
            a, b = ([(bits >> (i+offset)) & 1 for i in range(4)] for offset in (0, 4))
            for k in (1, 2, 3):
                builder = Builder(4)
                first = builder.mul(0, [1, 0, 1, 0], mask=True)
                y = builder.mul(builder.rotate(first, k), a, mask=True)
                z = builder.mul(builder.square(first), b, mask=True)
                graph = builder.finish(y, z)
                required = {i for i in range(4) if a[(i-k) % 4] or b[i]}
                self.assertEqual(slot_demand(graph)[1], required)
                bypassed = Builder(4)
                other = bypassed.finish(bypassed.mul(bypassed.rotate(0, k), a, mask=True),
                                        bypassed.mul(bypassed.square(0), b, mask=True))
                equivalent = target_maps(src, document(graph)) == target_maps(src, document(other))
                if equivalent:
                    self.assertEqual(remove_unobserved_mask(graph, 1), other)
                else:
                    with self.assertRaises(ValueError):
                        remove_unobserved_mask(graph, 1)


def legacy_identity():
    case = weighted_fold()
    src = case[0]
    src["nodes"] = [dict(op="linear", args=[0], weights=[
        [int(a == b) for b in range(4)] for a in range(4)])]
    src["outputs"] = [dict(node=1, slots=[0, 1, 2, 3])]
    return legacy((src, dict(version=1, width=4, ops=[["mask", 0, [1]*4]], outputs=[1]),
                   dict(blocks=[dict(end=1, tags=[], slots=[0, 1, 2, 3], rule="sum")])))


class StudyTests(unittest.TestCase):
    def test_reproduce_and_separate_controls(self):
        data, examples = study()
        self.assertEqual(load(RESULTS/"study.json"), json.loads(json.dumps(data)))
        self.assertFalse(data["decision_B"])
        self.assertEqual(data["summary"]["upstream"]["beats_input"], 2)
        self.assertEqual(data["summary"]["upstream"]["same_F"], 11)
        self.assertEqual(data["summary"]["constructed"]["same_P"], 5)
        self.assertEqual([r["order"] for r in data["exploratory_orders"] if r["ops"] == 14],
                         [(8, 4, 16, 32)])
        for k, triple in examples.items():
            files = [EXAMPLES/k/(s+".json") for s in ("source", "program", "witness")]
            self.assertEqual(VerifiedPlan.from_files(*files).ids, VerifiedPlan.from_case(triple).ids)

    def test_cli_emits_only_rechecked_program(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"winner"
            cmd = [sys.executable, "-m", "slotopt.optimize_sums", EXAMPLES/"fork64-reordered-seed", out]
            data = json.loads(subprocess.check_output(cmd, text=True))
            self.assertEqual(data["origin"], ["cover", 11, [32]])
            files = [out/(s+".json") for s in ("source", "program", "witness")]
            self.assertEqual(VerifiedPlan.from_files(*files).program_id, data["program"])
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_checked_runs_match_selected_plans(self):
        data = load(RESULTS/"ckks.json")
        self.assertEqual(data["settings"], CONFIG["ckks"])
        expected = {(n, label, trial): p for n, base, best in pairs()
                    for label, p in (("seed", base), ("winner", best))
                    for trial in range(CONFIG["ckks"]["trials"])}
        for r in data["runs"]:
            plan = expected.pop((r["name"], r["variant"], r["trial"]))
            self.assertEqual(plan.ids, (r["source"], r["program"], r["witness"]))
            self.assertEqual(list(plan.graph.outputs), r["outputs"])
            self.assertEqual(len(plan.graph.ops), r["steps"])
            self.assertLessEqual(r["max_abs_error"], CONFIG["ckks"]["tolerance"])
        self.assertFalse(expected)
        self.assertEqual(data["maximum"], max(r["max_abs_error"] for r in data["runs"]))
