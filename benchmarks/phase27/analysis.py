"""Per-case paired statistics and a post-hoc fixed-tape mask deletion control."""
from math import ceil
from statistics import median

import numpy as np

from benchmarks.phase23.analysis import decode, erase, masks
from benchmarks.polynomials import source_maps, target_maps
from slotopt.reductions import document
from .design import H, P


def pairs(rows, ids, rounds):
    """Refuse dropped pairs, duplicate programs and mismatched plaintexts."""
    values = {k: [] for k in ids}
    inputs = []
    for i in rounds:
        batch = [r for r in rows if int(r["pair"]) == i]
        if (sorted(int(r["position"]) for r in batch) != list(range(len(ids)))
                or {r["program"] for r in batch} != set(ids)
                or len({r["input_id"] for r in batch}) != 1):
            raise ValueError("incomplete or mismatched pair")
        inputs.append(batch[0]["input_id"])
        for r in batch:
            if not 0 <= float(r["max_abs"]) <= H["tolerance"] or int(r["elapsed_ns"]) <= 0:
                raise ValueError("invalid observation")
            values[r["program"]].append(int(r["elapsed_ns"]))
    if len(rows) != len(ids)*len(rounds) or len(set(inputs)) != len(rounds):
        raise ValueError("extra observations or repeated inputs")
    return values, inputs


def paired(left, right, seed):
    ds = np.array([a-b for a, b in zip(left, right, strict=True)])
    if ds.size != H["paired_rounds"]:
        raise ValueError("need every paired round")
    if not np.any(ds):
        return 0, 0, 0
    draw = np.random.default_rng(seed).choice(ds, size=(P["bootstrap"], len(ds)))
    lo, hi = np.quantile(np.median(draw, axis=1), [.025, .975])
    return int(np.median(ds)), float(lo), float(hi)


def verdict(same, intervals):
    if len(intervals) != H["repeats"]:
        raise ValueError("missing repeat")
    if same:
        if any(any(t) for t in intervals):
            raise ValueError("identical programs measured twice")
        return "identical"
    if all(lo > 0 for _, lo, _ in intervals):
        return "win"
    if all(hi < 0 for _, _, hi in intervals):
        return "loss"
    return "uncertain"


def break_even(extra, saving):
    return max(1, ceil(extra/saving)) if saving > 0 else None


def deletion_oracle(name, record):
    """Explore only subsets of existing masks. Do not synthesize new layouts."""
    policies = record["policies"]
    sources = {tuple(x["ids"]): x["case"] for x in record["pool"]}
    src, target, _ = sources[tuple(policies["seed"]["ids"])]
    chosen = sources[tuple(policies["J"]["ids"])][1]
    g = decode(target)
    want = source_maps(src)
    registers = sorted(masks(g), reverse=True)
    if len(registers) > 10 or len(registers) != g.counts().masks:
        raise ValueError("outside the small-graph deletion experiment")
    valid = []
    for subset in range(1 << len(registers)):
        trial = g
        for j, r in enumerate(registers):
            if subset & (1 << j):
                trial = erase(trial, r)
        tape = document(trial)
        if target_maps(src, tape) == want:
            c = trial.counts()
            valid.append((c.masks, c.depth, tape == chosen))
    best = min(v[:2] for v in valid)
    return dict(name=name, subsets=1 << len(registers), equivalent=len(valid),
                minimum_masks=best[0], depth_at_minimum=best[1],
                J_is_minimum=(*best, True) in valid)


def middle(rows, key):
    return median(int(r[key]) for r in rows)
