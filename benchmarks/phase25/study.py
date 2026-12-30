"""Deterministic search study. No hand programs supplied to the optimizer."""

import argparse
import csv
from dataclasses import asdict
from itertools import permutations
import json
from pathlib import Path

from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.demand import slot_demand
from slotopt.lowering import write_case
from slotopt.partial_sums import build, summaries, tree_steps, wanted
from slotopt.reductions import Candidate, document, dominates, search
from .cases import CONFIG, cases, references


def checked_plan(case):
    if difference(*case[:2]) is not None:
        raise AssertionError("candidate changes a public polynomial")
    return VerifiedPlan.from_case(case)


def examine(name, case, hand):
    plain = search(case, **CONFIG["limits"])
    catalog, entries, checked = {}, {}, set()
    base = plain.pools["S"][0]

    def record(c):
        plan = c.plan
        if plan.source_id != base.plan.source_id:
            raise AssertionError("different source")
        if plan.ids in entries:
            return entries[plan.ids]
        if plan.program_id not in checked:
            if checked_plan(c.case).ids != plan.ids:
                raise AssertionError("candidate snapshot changed")
            checked.add(plan.program_id)
        key = str(len(catalog))
        entries[plan.ids] = key
        catalog[key] = dict(program=plan.program_id, witness=plan.witness_id, work=plan.work,
                            ops=len(plan.graph.ops), counts=asdict(plan.graph.counts()), cost=c.cost)
        return key

    def describe(c):
        return dict(id=record(c), origin=c.origin, edits=c.edits)

    def audit(result):
        return dict(probes=result.probes.used, truncated=result.truncated,
                    failures=result.failures,
                    pools={p: [describe(c) for c in result.pools[p]] for p in CONFIG["policies"]},
                    winners={p: describe(result.winners[p]) for p in CONFIG["policies"]})

    row = dict(name=name, source=base.plan.source_id, input=record(base), catalog=catalog,
               variants={"main": audit(plain)})
    for label, opts in (("tree", dict(reuse="tree")), ("none", dict(reuse="none")),
                        ("coarse", dict(coarse=True))):
        row["variants"][label] = audit(search(case, **CONFIG["limits"], **opts))
    w = plain.winners
    j = w["J"]
    ref = None
    row["hand"] = None
    if hand is not None:
        ref = Candidate(hand, checked_plan(hand), ("reference",))
        row["hand"] = record(ref)
    row["programs"] = len(checked)
    row["boundaries"] = {}
    for label, cand in [("input", base), ("strict", w["S"]), ("selected", j)]:
        need = slot_demand(cand.plan.graph)
        row["boundaries"][label] = [dict(reg=r, demanded=sorted(need[r]))
                                    for r in cand.plan.ends if r not in cand.plan.graph.outputs]
    row["compare"] = dict(
        beats_input=dominates(j.cost, base.cost),
        beats_P=dominates(j.cost, w["P"].cost),
        same_P=j.plan.program_id == w["P"].plan.program_id,
        same_F=j.plan.program_id == w["F"].plan.program_id,
        beats_ZFH=ref is not None and all(dominates(j.cost, other.cost)
                                         for other in (w["Z"], w["F"], ref)))
    return row, j


def expanded_tree_control(case):
    """Exploratory stronger CSE baseline, outside the frozen primary search.

    Enumerate all 4! orders only on the reordered 64-slot constructed fork.
    The input order in the *first* consumer remains fixed.
    """
    src, _, proof = case
    graph = checked_plan(case).graph
    parent, = src["nodes"][-1]["args"]
    block = proof["blocks"][parent-1]
    goals = wanted(src["nodes"][-1], src["batch"], proof["blocks"][-1]["slots"])
    steps = next(tree_steps(block["slots"], goals, graph.width))
    if len(steps) != 4:
        raise ValueError("exploratory control expects four shifts")
    cut, start = proof["blocks"][-2]["end"], block["end"]
    values = summaries(graph, start, block["slots"], cut)
    records = []
    for order in permutations(steps):
        g = build(graph, cut, start, order, goals, set(values)-{start})
        w = dict(version=3, blocks=proof["blocks"][:-1]+[dict(proof["blocks"][-1], end=len(g.ops))])
        triple = (src, document(g), w)
        # Allow identical demand/fusion postprocessing, with no new structures.
        chosen = search(triple, structures=1, reuse="none").winners["J"]
        checked_plan(triple)
        checked_plan(chosen.case)
        records.append(dict(order=order, cost=chosen.cost, ops=len(chosen.plan.graph.ops),
                            program=chosen.plan.program_id))
    return records


def study():
    pool, controls = cases()
    hands = references()
    rows, examples = [], {}
    for origin, group in (("upstream", pool), ("constructed", controls)):
        for name, case in group.items():
            row, best = examine(name, case, hands.get(name))
            rows.append(dict(origin=origin, **row))
            if name in ("fork64", "fork64-reordered"):
                examples[name+"-seed"] = case
                examples[name+"-winner"] = best.case

    summaries_by_group = {}
    for group in ("upstream", "constructed"):
        subset = [r for r in rows if r["origin"] == group]
        summaries_by_group[group] = dict(
            graphs=len(subset), programs=sum(r["programs"] for r in subset),
            **{k: sum(r["compare"][k] for r in subset) for k in subset[0]["compare"]})
    evidence = summaries_by_group["upstream"]
    # Count upstream originals only. The fork variants are not independent samples.
    decision = evidence["beats_ZFH"] >= 2 and evidence["beats_P"] > 0
    return dict(summary=summaries_by_group, decision_B=decision, cases=rows,
                exploratory_orders=expanded_tree_control(controls["fork64-reordered"])), examples


def comparison(report, out):
    """Flat, per-graph view of counts. Missing hand controls stay blank."""
    writer = csv.writer(out, lineterminator="\n")
    policies = CONFIG["policies"]
    writer.writerow(["source", "case", "seed_ops", *(p+"_ops" for p in policies),
                     "hand_ops", "no_reuse_J", "tree_J", "coarse_A", "J_origin",
                     "J_rotations", "J_masks", "J_depth", "J_peak_live", "J_work",
                     "same_F", "same_P", "beats_ZFH"])
    for row in report["cases"]:
        table = row["catalog"]
        main = row["variants"]["main"]["winners"]

        def ops(variant, policy):
            return table[row["variants"][variant]["winners"][policy]["id"]]["ops"]

        selected = table[main["J"]["id"]]
        writer.writerow([row["origin"], row["name"], table[row["input"]]["ops"],
                         *(ops("main", p) for p in policies),
                         table[row["hand"]]["ops"] if row["hand"] is not None else "",
                         ops("none", "J"), ops("tree", "J"), ops("coarse", "A"),
                         main["J"]["origin"][0],
                         *(selected["counts"][k] for k in ("rotations", "masks", "depth", "peak_live")),
                         selected["work"], *(row["compare"][k] for k in ("same_F", "same_P", "beats_ZFH"))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    report, examples = study()
    args.dest.mkdir(parents=True, exist_ok=False)
    (args.dest/"study.json").write_text(json.dumps(report, sort_keys=True, separators=(",", ":"),
                                                  allow_nan=False)+"\n", encoding="utf-8")
    with (args.dest/"comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        comparison(report, stream)
    if args.examples:
        for name, case in examples.items():
            write_case(args.examples/name, case)
    print(json.dumps(report["summary"], sort_keys=True), "decision B:", report["decision_B"])


if __name__ == "__main__":
    main()
