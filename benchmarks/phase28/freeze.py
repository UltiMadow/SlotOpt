"""Choose before timing. Store executable triples and an independent polynomial audit."""
import argparse
from dataclasses import asdict
from pathlib import Path

from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.contextual import compatible, digest, optimize, price, select_pool
from slotopt.dag import DAG
from slotopt.replay import load
from .calibrate import ROOT, SPEC, save
from .design import cases, checksum, verify


def decide(src, policy, profiles):
    """Untrusted decisions. Return the target and witness for separate validation."""
    ps = compatible(profiles, len(src["input"]))
    kwargs = dict(widths=SPEC["widths"], limit=SPEC["transition_limit"])
    if policy in ("fixed","post"):
        dag = DAG(src, ps[-1], **kwargs)
        path = dag.solve()
        depth = ps[-1]["depth"] if policy == "fixed" else min(
            p["depth"] for p in ps if p["depth"] >= max(path.levels))
        return dag.export(path), depth, path.label(), {}
    if policy not in SPEC["policies"]:
        raise ValueError("unknown policy")
    calls = 1 if policy == "joint1" else 100
    candidate = optimize(src, ps, calls=calls, canonical=policy=="canonical",
                         shallowest=policy=="shallow", **kwargs)
    return (candidate.dag.export(candidate.path), candidate.profile["depth"], candidate.path.label(),
            dict(score=candidate.score, visits=candidate.visits, peak=candidate.peak, calls=calls))


def bind(triple, sid):
    return VerifiedPlan.from_case(triple, expected_source=sid, budget=SPEC["validation"])


def audit(src, profiles):
    sid = digest(src)
    ps = compatible(profiles, len(src["input"]))
    policies, artifacts = {}, {}
    for policy in SPEC["policies"]:
        triple, depth, label, stats = decide(src, policy, profiles)
        plan = bind(triple, sid)
        p = next(row for row in ps if row["depth"] == depth)
        cost = price(plan, p, stats.get("calls", 100))
        if "score" in stats and stats["score"] != cost.total_ns:
            raise ValueError("wrong predicted cost after lowering")
        if difference(*triple[:2]) is not None:
            raise ValueError("physical output polynomial changed")
        if plan.program_id in artifacts and artifacts[plan.program_id] != triple:
            raise ValueError("different witness tied to same physical tape")
        artifacts[plan.program_id] = triple
        policies[policy] = dict(ids=plan.ids, depth=depth, label=label, stats=stats,
                                predicted=asdict(cost), counts=asdict(plan.graph.counts()))
    # Reprice every unmerged path for each deployment horizon, across every depth.
    checks = []
    for calls in SPEC["R"]:
        full = optimize(src, ps, calls=calls, widths=SPEC["widths"], exhaustive=True,
                        limit=SPEC["transition_limit"])
        dep, _ = full.materialize(expected_source=sid, budget=SPEC["validation"])
        winner = policies[f"joint{calls}"]
        if dep.cost.total_ns != winner["stats"]["score"]:
            raise ValueError("merged search disagrees with full traversal")
        checks.append(dict(calls=calls, score=dep.cost.total_ns, depth=dep.cost.depth,
                           program=dep.plan.program_id))
    return dict(source=sid, policies=policies, artifacts=artifacts, enumeration=checks)


def prior(profiles):
    """Development replay only. Do not feed these outcomes back into calibration."""
    data = load("results/phase27/first/selection.json")["selection"]
    result = []
    for name, rec in data.items():
        ids = rec["policies"]
        src = ids["seed"]["ids"][0]
        plans = {e["ids"][1]:bind(e["case"], src) for e in rec["pool"]}
        pair = [plans[ids[k]["ids"][1]] for k in ("seed","J")]
        ps = [p for p in compatible(profiles, pair[0].graph.width) if p["depth"] in (2,3)]
        for mode in ("fixed","new"):
            pool = [p for p in ps if p["depth"] == 3] if mode == "fixed" else ps
            best = select_pool(pair, pool, 100, expected_source=src, cold=mode=="new")
            raw, opt = [price(plan, ps[-1], 100).online_ns for plan in pair]
            shallow = price(pair[1], ps[0], 100).online_ns
            result.append(dict(name=name, mode=mode, seed3_ns=raw, J3_ns=opt, J2_ns=shallow,
                               choice="seed" if best.plan.ids == pair[0].ids else "J",
                               depth=best.cost.depth))
    return result


def freeze(dest):
    profiles = verify()
    result = {}
    for name, src in cases().items():
        result[name] = audit(src, profiles)
        print(name, len(result[name]["artifacts"]), "verified tapes", flush=True)
    save(dest, dict(lock=checksum(ROOT/"lock.json"), cases=result, diagnostic=prior(profiles)))
    print(checksum(dest))


def selection():
    profiles = verify()
    path = ROOT/"selection.json"
    if checksum(path) != (ROOT/"selected.sha256").read_text().strip():
        raise ValueError("selection changed")
    record = load(path)
    if record["lock"] != checksum(ROOT/"lock.json") or list(record["cases"]) != list(cases()):
        raise ValueError("different corpus")
    for name, src in cases().items():
        if record["cases"][name]["source"] != digest(src):
            raise ValueError("wrong source")
    return profiles, record["cases"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    freeze(args.dest)
    if args.dest == ROOT/"selection.json":
        with (ROOT/"selected.sha256").open("x") as f:
            f.write(checksum(args.dest)+"\n")
