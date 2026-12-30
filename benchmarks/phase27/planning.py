"""Per-witness and per-strategy costs. No validator time is charged twice."""
from copy import deepcopy
from statistics import median
from time import perf_counter_ns as clock

from benchmarks.phase26.profile import measure
from slotopt.bridge import VerifiedPlan
from slotopt.partial_sums import ProbeBudget, propose
from slotopt.reductions import Candidate, attempts, bypass, choose, search
from slotopt.validation import validate
from .audit import evidence
from .design import H, LIMITS, P


def median_run(samples, key):
    return sorted(samples, key=lambda x: x[key])[len(samples)//2]


def isolated(seed, policy):
    """Replay one deployment policy only under a checked single-structure premise.

    The complete frozen search remains the selector. Abort this cost model if
    the generator offers any alternative strict structure or a trial fails.
    """
    bind_ns, calls = 0, 0

    def bind(case, pinned=None):
        nonlocal bind_ns, calls
        t = clock()
        plan = VerifiedPlan.from_case(case, expected_source=pinned, budget=H["budget"])
        bind_ns += clock()-t
        calls += 1
        return plan

    start = clock()
    case = seed if policy == "seed" else deepcopy(seed)
    base = Candidate(case, bind(case), ("input",))
    c = base
    if policy != "seed":
        budget = ProbeBudget(LIMITS["probes"])
        for _, _, _, graph in propose(case[0], case[2], base.plan.graph, budget):
            if graph != base.plan.graph:
                raise ValueError("single-structure timing premise failed")
        if budget.truncated:
            raise ValueError("proposal cutoff")
        if policy == "P":
            c = choose([base], base)
        if policy != "S":
            mode = "J" if policy == "P" else policy
            while True:
                edit = next(attempts(c, mode, False), None)
                if edit is None:
                    break
                r, why, changes = edit
                triple = bypass(c, r, why, changes)
                c = Candidate(triple, bind(triple, base.plan.source_id), c.origin,
                              c.edits+((r, why),))
        c = choose([c], base)
    ns = clock()-start
    return c.plan.ids, dict(total_ns=ns, verify_bind_ns=bind_ns, search_ns=ns-bind_ns, checks=calls)


def certificates(name, record, rng):
    rows = []
    for entry in record["pool"]:
        triple = entry["case"]
        ids = entry["ids"]
        for item in measure("held", name, triple, rng):
            if item["status"] not in ("ACCEPT", "EQUAL"):
                raise AssertionError("unapproved certificate")
            rows.append(dict(item, program=ids[1], witness=ids[2]))
        # Standalone validation and combined binding are alternative measurements.
        # Only isolated()'s inclusive pipeline is used for amortization.
        for strategy in ("paths", "memo"):
            counts = {}
            v = validate(*triple, budget=H["budget"], strategy=strategy, stats=counts)
            row = next(r for r in rows if r["method"] == strategy and r["witness"] == ids[2]
                       and r["program"] == ids[1])
            row.update(work=v.work, **counts)
    return rows


def costs(name, record, row, emitted, seed, rng):
    """Measure common evidence construction separately. Keep all warm trials."""
    rows, prep = [], []
    keys = list(P["strategies"])+["all-policies"]
    for trial in range(-1, P["validator_repeats"]):
        start = clock()
        rebuilt = evidence(row, emitted)
        ns = clock()-start
        if rebuilt != seed:
            raise AssertionError("adapter changed")
        if trial >= 0:
            prep.append(ns)
        rng.shuffle(keys)
        for policy in keys:
            if policy == "all-policies":
                t = clock()
                result = search(seed, **LIMITS)
                sample = dict(total_ns=clock()-t)
                ids = result.winners["J"].plan.ids
                which = "J"
            else:
                ids, sample = isolated(seed, policy)
                which = policy
            if tuple(record["policies"][which]["ids"]) != ids:
                raise AssertionError("standalone policy diverged from frozen selection")
            if trial >= 0:
                rows.append(dict(name=name, policy=policy, trial=trial, **sample))
    return int(median(prep)), rows
