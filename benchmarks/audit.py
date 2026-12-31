"""Validate raw timing records and regenerate summary and plot without a secret key."""

import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
import random
import re
from shutil import copytree
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.bert import DIGEST, PLANS
from benchmarks.budget import audit_storage, validate_storage
from benchmarks.capacity import manifest, workloads
from benchmarks.gather import WORKLOADS, plans
from benchmarks.hoist import CASES
from benchmarks import joint, projections, stacked
from benchmarks.run import PILOT, variants
from benchmarks.routes import audit_routes
from benchmarks.search import design
from benchmarks.storage import TILE_SCHEDULES
from benchmarks.tiles import tile_plans
from benchmarks.verify import audit_probes
from slotopt.schedule import Case, estimate


def check(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def record_key(row, compare_hoisting):
    check(all(row[k] in ("0", "1") for k in ("share", "fixed")), "invalid case flag")
    check(row.get("shifted", "0") in ("0", "1"), "invalid tile flag")
    check(row.get("stacked", "0") in ("0", "1"), "invalid stacked flag")
    kind = stacked.Stacked if int(row.get("stacked", 0)) else Case
    case = kind(int(row["r"]), int(row["b"]), bool(int(row["share"])),
                bool(int(row["fixed"])), int(row.get("gather_width", 0)),
                bool(int(row.get("shifted", 0))))
    if compare_hoisting:
        check(row["hoist"] in ("0", "1"), "invalid hoist flag")
        return case, bool(int(row["hoist"]))
    return case


def operation_counts(n, batch, slots, plan, projections=3):
    if isinstance(plan, stacked.Stacked):
        # Singletons need two broadcasts each and alternating copies need one.
        if projections not in (1, 2, 3, 4):
            raise ValueError("unsupported number of packed projections")
        broadcasts = (0, 2, 5, 8)[projections-1]
        b = plan.b
        offsets = set(range(1, b)) | set(range(b, n, b))
        if projections > 1:
            offsets.add(n)
        if projections > 2:
            offsets.add(2*n)
        counts = dict(rotations=b-1+(n-1)//b+broadcasts, offsets=len(offsets),
                      products=n, masks=projections if projections > 1 else 0,
                      additions=n-1+broadcasts)
        return counts, {k*batch for k in offsets}, [b-1]
    stat = estimate(n, batch, slots, plan, projections=projections)
    counts = dict(rotations=stat.rotations, offsets=len(stat.offsets), products=stat.products,
                  masks=stat.masks, additions=stat.additions + max(0, stat.masks-1))
    return counts, stat.offsets, [stat.early, stat.gather_rotations - stat.gather_outer]


def audit_file(path, expected_cases, *, compare_hoisting=False, hoist_only=False, projections=3):
    meta = json.loads(path.with_suffix(".json").read_text())
    repeats = meta["repeats"]
    samples = {p: [] for p in variants(expected_cases, compare_hoisting)}
    seen = set()
    position = set()
    details = {}
    shifts = set()
    errors = {}
    levels = {}
    n_batch = None
    order = random.Random(meta["seed"])
    rounds = {}
    for iteration in range(-1, repeats):
        rounds[iteration] = list(samples)
        order.shuffle(rounds[iteration])
    for row in records(path):
        n, batch, slots = (int(row[k]) for k in ("n", "batch", "slots"))
        if n_batch is None:
            n_batch = (n, batch)
        check((n, batch) == n_batch, "mixed shape")
        check(slots == meta["logical_slots"] and int(row["depth"]) == meta["depth"]
              and int(row["seed"]) == meta["seed"], "configuration mismatch")
        case = record_key(row, compare_hoisting)
        check(case in samples, "unexpected schedule")
        plan, hoist = case if compare_hoisting else (case, hoist_only)
        counts, offsets, sources = operation_counts(n, batch, slots, plan, projections)
        shifts.update(offsets)
        if compare_hoisting or hoist_only:
            active = [count for count in sources if count > 1 and hoist]
            counts.update(hoist=int(hoist), precomputations=len(active), fast_rotations=sum(active))
        check(all(int(row[k]) == v for k, v in counts.items()), "operation count mismatch")
        i, pos = int(row["iteration"]), int(row["position"])
        check(-1 <= i < repeats and 0 <= pos < len(samples), "invalid round or position")
        check((i, case) not in seen and (i, pos) not in position, "duplicate observation")
        check(rounds[i][pos] == case, "order differs from recorded seed")
        seen.add((i, case))
        position.add((i, pos))
        error, ms = float(row["max_abs_error"]), float(row["online_ms"])
        check(0 <= error < 1e-6 and 0 < ms < math.inf, "invalid error or timing")
        details[case] = counts
        errors[case] = max(errors.get(case, 0), error)
        levels.setdefault(case, set()).add(int(row["output_level"]))
        if i >= 0:
            samples[case].append(ms)
    check(len(seen) == len(samples)*(repeats+1), "missing measurement")
    check(sorted(shifts) == meta["offsets_union"], "wrong key union")
    summary = {}
    for key, times in samples.items():
        p = key[0] if compare_hoisting else key
        check(len(levels[key]) == 1, "inconsistent level")
        q1, mid, q3 = np.percentile(times, [25, 50, 75])
        summary[key] = dict(n=n, batch=batch, depth=meta["depth"], r=p.r, b=p.b,
                            share=int(p.share), fixed=int(p.fixed), **details[key],
                            output_level=next(iter(levels[key])), repeats=repeats,
                            q1_ms=q1, median_ms=mid, q3_ms=q3, max_abs_error=errors[key])
    return summary


def audit_gather(root, output):
    rows = []
    for name, (n, batch, *_) in WORKLOADS.items():
        path = root / "phase6" / (name + ".csv")
        meta = json.loads(path.with_suffix(".json").read_text())
        check(meta["depth"] == 2 and meta["logical_slots"] == 4096, "wrong context")
        if name == "bert":
            check(meta["source"]["sha256"] == DIGEST, "unexpected BERT checkpoint")
        cases = plans(name)
        summary = audit_file(path, cases)
        baseline = min(cases[:-2], key=lambda p: summary[p]["median_ms"])
        grouped = cases[-1]
        times = {p: {} for p in cases}
        for row in records(path):
            i = int(row["iteration"])
            case = record_key(row, False)
            if i >= 0:
                times[case][i] = float(row["online_ms"])
        for case, result in summary.items():
            check((result["n"], result["batch"]) == (n, batch), "unexpected workload")
            wins = sum(times[grouped][i] < t for i, t in times[case].items())
            rows.append(dict(workload=name, gather_width=case.gather_width, **result,
                             reference_b=baseline.b, grouped_wins_vs_row=wins,
                             median_over_grouped=result["median_ms"]/summary[grouped]["median_ms"]))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "gather.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Gather: {sum(r['repeats'] for r in rows)} timed runs")
    print("Maximum error including warmups", max(r["max_abs_error"] for r in rows))


def audit_hoist(root, output):
    path = root / "phase7/bert.csv"
    meta = json.loads(path.with_suffix(".json").read_text())
    check(meta["depth"] == 2 and meta["logical_slots"] == 4096, "wrong context")
    check(meta["source"]["sha256"] == DIGEST, "unexpected BERT checkpoint")
    summary = audit_file(path, CASES, compare_hoisting=True)
    times = {key: {} for key in summary}
    for row in records(path):
        i = int(row["iteration"])
        if i >= 0:
            times[record_key(row, True)][i] = float(row["online_ms"])
    rows = []
    for (case, hoist), result in summary.items():
        check((result["n"], result["batch"]) == (128, 8), "wrong shape")
        check(result["output_level"] == summary[case, False]["output_level"], "level changed")
        regular = times[case, False]
        wins = sum(times[case, True][i] < t for i, t in regular.items())
        grouped = times[CASES[-1], hoist]
        matched = sum(grouped[i] < t for i, t in times[case, hoist].items())
        rows.append(dict(gather_width=case.gather_width, **result,
                         hoisted_wins_vs_regular=wins, grouped_wins_vs_row=matched))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "hoist.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Hoisting: {sum(r['repeats'] for r in rows)} timed runs")
    print("Maximum error including warmups", max(r["max_abs_error"] for r in rows))
    return {case: summary[case, True] for case in CASES}


def audit_tiles(root, output):
    derived = []
    for name, (n, batch, *_) in WORKLOADS.items():
        path = root / "phase9" / (name + ".csv")
        meta = json.loads(path.with_suffix(".json").read_text())
        check(meta["depth"] == 2 and meta["logical_slots"] == 4096, "wrong context")
        cases = tile_plans(name)
        summary = audit_file(path, cases, hoist_only=True)
        if name == "bert":
            check(meta["source"]["sha256"] == DIGEST, "unexpected BERT checkpoint")
            sizes = validate_storage(records(root / "phase9/storage.csv"),
                                     {2: meta}, {2: summary}, TILE_SCHEDULES)
            print("Tile key sizes (MiB)", {v["schedule"]: v["key_mib"] for v in sizes})
        times = {p: {} for p in cases}
        for row in records(path):
            i = int(row["iteration"])
            if i >= 0:
                times[record_key(row, False)][i] = float(row["online_ms"])
        for p, result in summary.items():
            check((result["n"], result["batch"]) == (n, batch), "unexpected workload")
            wins = {label: sum(t < times[other][i] for i, t in times[p].items())
                    for label, other in zip(("wins_vs_base", "wins_vs_adjacent",
                                             "wins_vs_direct_tiles", "wins_vs_grouped_tiles"),
                                            cases, strict=True)}
            derived.append(dict(workload=name, shifted=int(p.shifted), gather_width=p.gather_width,
                                **result, **wins))
    with (output / "tiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=derived[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(derived)
    print(f"Tiles: {sum(r['repeats'] for r in derived)} timed runs")
    print("Maximum error including warmups", max(r["max_abs_error"] for r in derived))


def audit_capacity(directory, output):
    design = json.loads((directory / "design.json").read_text())
    check(design == manifest(), "unexpected capacity design")
    groups = workloads(design)
    expected_files = {f"n{n}-b{batch}.{ext}" for (n, batch), cases in groups.items()
                      if cases for ext in ("csv", "json")} | {"design.json"}
    found = {p.name for p in directory.iterdir() if p.suffix in (".csv", ".json")}
    check(expected_files == found, "unexpected or missing capacity files")
    stats = {}
    for (n, batch), cases in groups.items():
        if not cases:
            continue
        path = directory / f"n{n}-b{batch}.csv"
        meta = json.loads(path.with_suffix(".json").read_text())
        expected = dict(depth=design["depth"], logical_slots=design["slots"],
                        seed=design["seed"], repeats=design["repeats"], warmup=1,
                        source="synthetic uniform [-1, 1]", omp_threads="1", blas_threads="1")
        check(all(meta[k] == value for k, value in expected.items()), "unexpected capacity settings")
        summary = audit_file(path, cases, hoist_only=True)
        paired = {p: {} for p in cases}
        for row in records(path):
            i = int(row["iteration"])
            if i >= 0:
                paired[record_key(row, False)][i] = float(row["online_ms"])
        baseline = cases[0]
        for case, result in summary.items():
            check((result["n"], result["batch"]) == (n, batch), "incorrect capacity shape")
            check(result["output_level"] == 1 + int(case.shifted), "unexpected output level")
            wins = sum(t < paired[baseline][i] for i, t in paired[case].items())
            ratio = summary[baseline]["median_ms"] / result["median_ms"]
            stats[n, batch, case.r] = dict(**result, shifted=int(case.shifted),
                                           gather_width=case.gather_width,
                                           wins_vs_base=wins if case.shifted else None,
                                           base_over_plan=ratio if case.shifted else None)
    rows = []
    for cell in design["cells"]:
        n, batch, r = (cell[k] for k in ("n", "batch", "r"))
        values = stats.get((n, batch, r), {})
        row = dict(n=n, batch=batch, periods=design["slots"]//(n*batch), r=r, status=cell["status"])
        row.update(values)
        rows.append(row)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "capacity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Capacity: {sum(s['repeats'] for s in stats.values())} timed runs")
    print("Maximum error including warmups", max(s["max_abs_error"] for s in stats.values()))


def audit_joint(directory, output):
    meta = json.loads((directory / "calibration.json").read_text())
    expected = dict(offsets=[1, 3, 16, 64, 512], repeats=25, warmup=5, seed=joint.CAL_SEED,
                    logical_slots=joint.SLOTS, depth=2, omp_threads="1", blas_threads="1")
    check(all(meta[k] == v for k, v in expected.items()), "wrong joint calibration settings")
    order = random.Random(joint.CAL_SEED)
    samples = {op: [] for op in joint.OPS}
    raw = records(directory / "calibration.csv")
    check(len(raw) == len(samples)*30, "wrong number of calibration calls")
    rows = iter(raw)
    for i in range(-5, 25):
        ops = list(joint.OPS)
        order.shuffle(ops)
        for op in ops:
            row = next(rows)
            k = meta["offsets"][i % 5] if op.startswith(("fast", "rot")) else 0
            check(row["op"] == op and int(row["iteration"]) == i and int(row["rotation_offset"]) == k,
                  "unexpected calibration call")
            ms = float(row["ms"])
            check(0 < ms < math.inf, "invalid calibration duration")
            if i >= 0:
                samples[op].append(ms)
    costs = {op: median(times) for op, times in samples.items()}
    frozen = json.loads((directory / "design.json").read_text())
    check(frozen == joint.design(costs), "joint selection differs from calibration")
    plans, policies = [], []
    for name, spec in frozen["workloads"].items():
        path = directory / (name + ".csv")
        run = json.loads(path.with_suffix(".json").read_text())
        for field in ("openfhe", "python", "numpy", "ring_dimension", "logical_slots",
                      "depth", "scale_mod_size", "security", "omp_threads", "blas_threads"):
            check(run[field] == meta[field], "calibration and run disagree")
        check(run["seed"] == joint.SEED and run["repeats"] == joint.REPEATS and run["warmup"] == 1,
              "wrong schedule trial settings")
        if name == "bert":
            check(run["source"]["sha256"] == DIGEST, "unexpected checkpoint")
        else:
            check(run["source"] == "synthetic uniform [-1, 1]", "unexpected synthetic source")
        cases = joint.measured(spec)
        result = audit_file(path, cases, hoist_only=True)
        best = min(range(len(cases)), key=lambda i: result[cases[i]]["median_ms"])
        lowest = result[cases[best]]["median_ms"]
        group = []
        for i, p in enumerate(cases):
            values = result[p]
            check((values["n"], values["batch"]) == joint.WORKLOADS[name], "wrong joint shape")
            check(values["output_level"] == 1 + int(p.fixed), "incorrect product level")
            predicted = spec["measured"][i]["predicted_ms"]
            actual = values["median_ms"]
            group.append(dict(workload=name, exhaustive=int(spec["exhaustive"]),
                              candidates=spec["candidates"], measured=len(cases), plan_id=i,
                              shifted=int(p.shifted), gather_width=p.gather_width, **values,
                              predicted_ms=predicted, prediction_error_pct=100*(predicted/actual-1),
                              best_id=best, best_ms=lowest, gap_pct=100*(actual/lowest-1)))
        plans.extend(group)
        for policy, i in spec["selected"].items():
            policies.append(dict(policy=policy, **group[i]))
    output.mkdir(exist_ok=True, parents=True)
    for name, entries in (("joint", plans), ("policies", policies)):
        with (output / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=entries[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(entries)
    print(f"Joint search: {len(plans)} plans, {sum(p['repeats'] for p in plans)} timed runs")
    print("Maximum error including warmups", max(p["max_abs_error"] for p in plans))


def paired_comparison(path, cases, shifted, n, batch, levels, m=None):
    table = audit_file(path, cases, hoist_only=True, projections=3 if m is None else m)
    times = {p: {} for p in cases}
    for row in records(path):
        check(row.get("projections") == (None if m is None else str(m)), "incorrect projection count")
        i = int(row["iteration"])
        if i >= 0:
            times[record_key(row, False)][i] = float(row["online_ms"])
    for p, result in table.items():
        check((result["n"], result["batch"]) == (n, batch), "incorrect stacked shape")
        check(result["output_level"] == levels[p], "incorrect stacked level")
        wins = sum(times[shifted][i] < t for i, t in times[p].items())
        yield dict(stacked=int(isinstance(p, stacked.Stacked)), shifted=int(p.shifted),
                   gather_width=p.gather_width, **result,
                   shifted_wins_vs_row=wins if p != shifted else None,
                   median_over_shifted=result["median_ms"]/table[shifted]["median_ms"])


def audit_stacked(directory, output):
    derived = []
    for name, (n, batch, *_) in stacked.WORKLOADS.items():
        path = directory / (name + ".csv")
        meta = json.loads(path.with_suffix(".json").read_text())
        expected = dict(depth=2, logical_slots=4096, warmup=1, repeats=stacked.REPEATS,
                        seed=stacked.SEED, omp_threads="1", blas_threads="1")
        check(all(meta[k] == v for k, v in expected.items()), "incorrect stacked settings")
        if name == "bert":
            check(meta["source"]["sha256"] == DIGEST, "unexpected checkpoint")
        else:
            check(meta["source"] == "synthetic uniform [-1, 1]", "unexpected synthetic source")
        cases = stacked.plans(name)
        levels = {p: 1 + int(p != cases[0]) for p in cases}
        for row in paired_comparison(path, cases, cases[1], n, batch, levels):
            derived.append(dict(workload=name, **row))
    output.mkdir(exist_ok=True, parents=True)
    with (output / "stacked.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=derived[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(derived)
    print(f"Side-by-side: {sum(r['repeats'] for r in derived)} timed runs")
    print("Maximum error including warmups", max(r["max_abs_error"] for r in derived))


def audit_projections(directory, output):
    check(json.loads((directory / "design.json").read_text()) == projections.design(verify=False),
          "incorrect projection design or routing coverage")
    derived = []
    cases = projections.CASES
    for seed, m in projections.TRIALS:
        path = directory / f"seed{seed}-m{m}.csv"
        meta = json.loads(path.with_suffix(".json").read_text())
        expected = dict(depth=2, logical_slots=4096, seed=seed, warmup=1, repeats=15,
                        omp_threads="1", blas_threads="1", source=projections.source(seed, m),
                        ring_dimension=16384, scale_mod_size=50,
                        hoisting="all schedules, per-source precomputation inside online evaluation")
        check(all(meta[k] == v for k, v in expected.items()), "incorrect projection settings")
        levels = {p: 2 if p.shifted or m > 1 else 1 for p in cases}
        for row in paired_comparison(path, cases, cases[0], 128, 8, levels, m):
            derived.append(dict(seed=seed, projections=m, **row))
    output.mkdir(exist_ok=True, parents=True)
    with (output / "projections.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=derived[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(derived)
    print(f"Projection count: {sum(r['repeats'] for r in derived)} timed runs")
    print("Maximum error including warmups", max(r["max_abs_error"] for r in derived))


def audit_search(directory):
    specs = json.loads((directory / "design.json").read_text())
    meta = json.loads((directory / "timings.json").read_text())
    costs = specs["costs"]
    records_cal = records(directory / "calibration.csv")
    for op, value in costs.items():
        measurements = [float(row["ms"]) for row in records_cal
                        if row["op"] == op and int(row["iteration"]) >= 0]
        check(len(measurements) == 25 and median(measurements) == value, "invalid calibration")
    measured = [Case(**d) for d in specs["measured_cases"]]
    result = audit_file(directory / "timings.csv", measured)
    first = next(iter(result.values()))
    n, batch = first["n"], first["batch"]
    all_plans, pools, picks = design(n, batch, meta["logical_slots"], costs, n <= 16)
    check(set(measured) == pools["free"] | pools["fixed"], "wrong measured pool")
    selected = records(directory / "selection.csv")
    check(len(selected) == 6 and len({(r["boundary"],r["model"]) for r in selected}) == 6,
          "incomplete model comparisons")
    for row in selected:
        mode, model = row["boundary"], row["model"]
        check(int(row["candidates"]) == len(all_plans[mode]) and
              int(row["measured"]) == len(pools[mode]), "incorrect pool size")
        chosen = picks[mode][model]
        check(Case(**specs["selected"][mode][model]) == chosen, "selection changed")
        check((chosen.r, chosen.b) == (int(row["r"]), int(row["b"])), "schedule mismatch")
        best = min(sorted(pools[mode]), key=lambda p: result[p]["median_ms"])
        check((best.r, best.b) == (int(row["best_r"]), int(row["best_b"])), "winner mismatch")
        a, b = result[chosen]["median_ms"], result[best]["median_ms"]
        check(abs(a-float(row["median_ms"])) < 1e-8 and abs(b-float(row["best_ms"])) < 1e-8
              and abs(100*(a/b-1)-float(row["gap_pct"])) < 1e-8, "invalid gap")
    return result


def plot_bert(summary):
    """Horizontal bars and IQR whiskers, in milliseconds."""
    ceiling = 250 * math.ceil(max(v["q3_ms"] for v in summary.values()) / 250)
    left, span = 265, 530
    def x(value):
        return left + span * value/ceiling
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 340" role="img">',
           '<title>Online latency for three encrypted BERT projections, eight tokens</title>',
           '<rect width="920" height="340" rx="12" fill="#f8fafc"/>',
           '<g font-family="Helvetica,Arial,sans-serif" fill="#192e43">',
           '<text x="24" y="34" font-size="21" font-weight="bold">BERT QKV · online latency</text>',
           '<text x="24" y="58" font-size="14">128 features, 8 tokens, one CPU thread · median of 10 runs, whiskers show the middle 50%</text>']
    for i in range(5):
        value = ceiling*i/4
        svg.extend([f'<path d="M{x(value)} 84V282" stroke="#d8e1eb"/>',
                    f'<text x="{x(value)}" y="303" font-size="13" text-anchor="middle">{value:g}</text>'])
    labels = ["Independent BSGS", "Shared BSGS", "Client packs replicas", "Server creates replicas"]
    for i, (plan, name) in enumerate(zip(PLANS, labels, strict=True)):
        v = summary[plan]
        lo, mid, hi = [x(v[k]) for k in ("q1_ms", "median_ms", "q3_ms")]
        y = 106 + 50*i
        color = ("#73869c", "#3a628c", "#007865", "#aa4e25")[i]
        svg.extend([f'<text x="24" y="{y+5}" font-size="16">{name}</text>',
                    f'<rect x="{left}" y="{y-12}" width="{mid-left}" height="24" fill="{color}"/>',
                    f'<path d="M{lo} {y}H{hi} M{lo} {y-7}v14 M{hi} {y-7}v14" stroke="#0b1c27" stroke-width="2"/>',
                    f'<text x="898" y="{y+5}" text-anchor="end" font-size="16">{v["median_ms"]:.1f} ms</text>'])
    svg.append('<text x="24" y="326" font-size="13">First-layer linear maps only. Client preparation, network and decryption excluded.</text></g></svg>')
    return "\n".join(svg) + "\n"


def audit(root, output):
    # Phase 14 shares deterministic per-workload metadata with the first run.
    # Keep every independent measurement and verify the archived hash before use.
    manifest = root / "shared-metadata.json"
    if not manifest.is_file():
        return _audit(root, output)
    with TemporaryDirectory() as temp:
        view = copytree(root, Path(temp)/"study", symlinks=True)
        original = Path(__file__).resolve().parents[1] / "results"
        for key, expected in json.loads(manifest.read_text()).items():
            check(re.fullmatch(r"phase[0-9]+/[a-zA-Z0-9_-]+\.json", key), "invalid metadata path")
            dest = view / key
            check(not dest.parent.is_symlink(), "invalid metadata directory")
            data = (original / key).read_bytes()
            check(sha256(data).hexdigest() == expected, f"shared metadata changed: {key}")
            with dest.open("xb") as f:
                f.write(data)
        return _audit(view, output)


def _audit(root, output):
    all_rows = []
    def append(workload, table):
        all_rows.extend(dict(workload=workload, **row) for row in table.values())
    pilot = audit_file(root / "phase2/pilot.csv", PILOT)
    append("pilot", pilot)
    if (root / "phase3").exists():
        audit_probes(root / "phase3/verification.json")
    for name in ("n16-b1", "n64-b1", "n64-b16"):
        append(name, audit_search(root / "phase4" / name))
    meta = json.loads((root / "phase5/bert.json").read_text())
    check(meta["source"]["sha256"] == DIGEST, "unexpected BERT checkpoint")
    bert = audit_file(root / "phase5/bert.csv", PLANS)
    append("bert", bert)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    (output / "bert.svg").write_text(plot_bert(bert), encoding="utf-8")
    if (root / "phase6").exists():
        audit_gather(root, output)
    if (root / "phase7").exists():
        hoisted = audit_hoist(root, output)
        if (root / "phase8").exists():
            audit_storage(root, output, pilot, hoisted)
    if (root / "phase9").exists():
        audit_tiles(root, output)
    if (root / "phase10").exists():
        audit_capacity(root / "phase10", output)
    if (root / "phase11").exists():
        audit_joint(root / "phase11", output)
    if (root / "phase12").exists():
        audit_routes(root)
    if (root / "phase13").exists():
        audit_stacked(root / "phase13", output)
    if (root / "phase15").exists():
        check((root / "phase13").is_dir(), "missing phase 13 comparison for routing checks")
        audit_routes(root, controls=True)
    if (root / "phase16").exists():
        audit_projections(root / "phase16", output)
    print(f"Phases 2, 4, 5: {len(all_rows)} schedules, {sum(r['repeats'] for r in all_rows)} timed runs")
    print("Maximum error including warmups", max(r["max_abs_error"] for r in all_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/report"))
    args = parser.parse_args()
    audit(args.root, args.output)
