"""Holdout selection and independent exact checks before any backend timing."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from benchmarks.phase23.design import digest, polynomial_digest
from benchmarks.phase23.sources import combine, expected
from benchmarks.phase24.cases import binary, block, linear, source
from benchmarks.phase26.cases import archived
from benchmarks.phase26.study import edits, output_csv
from benchmarks.polynomials import source_maps, target_maps
from slotopt.bridge import VerifiedPlan
from slotopt.reductions import search
from slotopt.replay import load
from slotopt.validation import validate
from .capture import reference
from .design import H, P, LIMITS, OLD, DATA, verify, frame, spellings, file_id, save


def shape(row):
    return row["n"]//row["g"], row["g"], row["batch"]


def oracle(row, output):
    inputs = {"x": np.empty(shape(row))}
    return expected(lambda x: reference(row["template"], x), inputs, output)


def overlap(row):
    """Compare logical functions even for cases where lowering fails."""
    m, _, b = shape(row)
    size = m//2*b
    logical = polynomial_digest(oracle(row, list(range(size))))
    same = []
    for name in OLD["grid"]["dev"]:
        def dev(x):
            return combine(name, x.sum(1), m//2)
        if dev(np.ones(shape(row))).shape != (m//2, b):
            continue
        other = expected(dev, {"x":np.empty(shape(row))}, list(range(size)))
        if logical == polynomial_digest(other):
            same.append(name)
    return logical, same


def evidence(row, emitted):
    """Use the same group-start and cut conventions as the Phase 26 grid."""
    groups, g, batch = shape(row)
    n = row["n"]
    packed, output, graph = emitted["input"], emitted["output"], emitted["target"]
    mid = [(k//batch//g)*batch+k%batch if type(k) is int and k//batch % g == 0
           else "zero" for k in packed]
    cut = min(int(r) for r, names in emitted["origins"].items() if "SUM" in names)
    end = len(graph["ops"])
    nodes = [linear(0, binary(n, [range(j*g, (j+1)*g) for j in range(groups)])),
             dict(op="square", args=[1])]
    blocks = [block(cut, mid), block(cut+1, list(mid), "default")]
    half = groups//2
    if row["template"] == "square_strided_slice":
        nodes.append(linear(2, binary(groups, [{2*j} for j in range(half)])))
        blocks.append(block(end, output))
    else:
        nodes.append(dict(op="add", args=[1, 2]))
        blocks.append(block(cut+2, list(mid), "default"))
        for part, last in enumerate((cut+3, end-1)):
            nodes.append(linear(3, binary(groups, [{j+part*half} for j in range(half)])))
            blocks.append(block(last, list(output)))
        nodes.append(dict(op="add", args=[4, 5]))
        blocks.append(block(end, list(output), "default"))
    spec = source(packed, n, batch, nodes, list(output))
    return spec, graph, dict(version=3, blocks=blocks)


def attempts(path):
    meta = load(path/"capture.json")
    if meta != dict(lock=file_id(DATA/"lock.json"), attempts=file_id(path/"attempts.jsonl")):
        raise ValueError("capture mismatch")
    seen = defaultdict(list)
    for line in (path/"attempts.jsonl").read_text().splitlines():
        entry = json.loads(line)
        seen[entry["id"]].append(entry)
    rows = frame()
    if list(seen) != [r["id"] for r in rows]:
        raise ValueError("holding frame changed")
    for row in rows:
        runs = seen[row["id"]]
        if [v["form"] for v in runs] != spellings(row):
            raise ValueError("omitted or reordered spelling")
        yield row, runs


def judge(case, want, failures, label):
    effect = "EQUAL" if target_maps(*case[:2]) == want else "CHANGED"
    verdicts = {s:validate(*case, budget=H["budget"], strategy=s) for s in ("paths", "memo")}
    if effect == "CHANGED" and any(v.status == "ACCEPT" for v in verdicts.values()):
        failures.append(label)
    return dict(effect=effect, **{s:v.status for s, v in verdicts.items()},
                detail=verdicts["paths"].detail, memo_detail=verdicts["memo"].detail)


def safe(row):
    return row["effect"] == "EQUAL" and row["paths"] == row["memo"] == "ACCEPT"


def select(folder):
    verify()
    development = {digest(a["fixture"]["target"]) for a in archived() if a["status"] == "EXACT"}
    audit, selection, mutants, errors = [], {}, [], []
    for row, runs in attempts(folder):
        name = row["id"]
        logical, same = overlap(row)
        record = dict(name=name, template=row["template"], logical=logical, overlap="|".join(same),
                      attempts=len(runs), compiled=any(a.get("compiled", False) for a in runs),
                      imported=any(a.get("imported", False) for a in runs), eligible=False)
        audit.append(record)
        emitted = next((a for a in runs if a.get("imported")), None)
        if emitted is None:
            record["detail"] = " | ".join(a.get("error", a["stage"]) for a in runs)
            continue
        record.update(form=emitted["form"], target_seen=digest(emitted["target"]) in development,
                      concrete=all(emitted.get("concrete", {}).get(k, False)
                                   for k in ("tensor", "toy", "replay")))
        want = oracle(row, emitted["output"])
        try:
            case = evidence(row, emitted)
        except (ValueError, KeyError) as exc:
            record["detail"] = "evidence unavailable: "+str(exc)
            continue
        if source_maps(case[0]) != want:
            raise AssertionError("source and tensor specification disagree: "+name)
        record.update(judge(case, want, errors, name))
        for kind, reg, changed in edits(case):
            mutants.append(dict(name=name, change=kind, reg=reg,
                                **judge(changed, want, errors, name+"/"+kind)))
        if not safe(record) or not record["concrete"]:
            continue
        result = search(case, **LIMITS)
        selected, snapshots = {}, {}
        for candidates in result.pools.values():
            for candidate in candidates:
                plan = candidate.plan
                if plan.ids in snapshots:
                    continue
                findings = judge(candidate.case, want, errors, name+"/"+plan.program_id)
                if not safe(findings):
                    errors.append(name+"/candidate-check")
                    continue
                alt = VerifiedPlan.from_case(candidate.case, strategy="memo", budget=H["budget"])
                if alt.ids != plan.ids or alt.graph != plan.graph:
                    raise AssertionError("binding differed")
                snapshots[plan.ids] = candidate
        winners = {"seed": result.pools["S"][0], **result.winners}
        if not all(w.plan.ids in snapshots for w in winners.values()):
            continue
        for policy in P["strategies"]:
            w = winners[policy]
            selected[policy] = dict(ids=w.plan.ids, origin=w.origin, edits=w.edits,
                                    cost=w.cost, counts=asdict(w.plan.graph.counts()))
        record.update(programs=len({w.plan.program_id for w in winners.values()}),
                      witnesses=len({w.plan.ids for w in winners.values()}),
                      max_depth=max(w.plan.graph.counts().depth for w in winners.values()))
        record["eligible"] = record["max_depth"] <= H["depth"]
        selection[name] = dict(policies=selected, eligible=record["eligible"],
                               failures=result.failures, truncated=result.truncated,
                               probes=result.probes.used,
                               pool=[dict(ids=ids, case=c.case) for ids, c in snapshots.items()])
    return audit, mutants, dict(lock=file_id(DATA/"lock.json"), capture=file_id(folder/"attempts.jsonl"),
                                unsafe=errors, selection=selection)


def summarize(audit, mutants, decisions):
    def counts(rs):
        return dict(total=len(rs), **{k:sum(bool(r.get(k)) for r in rs)
                                      for k in ("compiled","imported","concrete","eligible","target_seen")},
                    exact=sum(r.get("effect") == "EQUAL" for r in rs),
                    both=sum(r.get("paths") == r.get("memo") == "ACCEPT" for r in rs))
    groups = {t:counts([r for r in audit if r["template"] == t]) for t in P["templates"]}
    return dict(all=counts(audit), templates=groups,
                new_function=counts([r for r in audit if not r["overlap"]]),
                mutations=dict(Counter("/".join(m[k] for k in ("effect", "paths", "memo"))
                                       for m in mutants)), unsafe=decisions["unsafe"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    rows, mutations, decisions = select(args.folder)
    summary = summarize(rows, mutations, decisions)
    output_csv(args.folder/"coverage.csv", rows)
    output_csv(args.folder/"mutations.csv", mutations)
    save(args.folder/"audit.json", summary)
    save(args.folder/"selection.json", decisions)
    print(summary, "selection", file_id(args.folder/"selection.json"))
    if decisions["unsafe"]:
        raise SystemExit("unsafe result, do not time")
