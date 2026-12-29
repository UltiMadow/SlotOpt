"""Match isolated OpenFHE storage observations with paired CPU measurements."""

import csv
import json
import math

from benchmarks.storage import SCHEDULES, spec


def validate_storage(rows, metadata, medians, schedules=SCHEDULES):
    result = {}
    observed = set()
    for row in rows:
        name = row["schedule"]
        if name not in schedules or row["trial"] not in ("0", "1"):
            raise ValueError("unexpected storage measurement")
        key = name, row["trial"]
        if key in observed:
            raise ValueError("duplicate storage measurement")
        observed.add(key)
        case = schedules[name]
        n, batch, depth, hoist = spec(name)
        meta, timing = metadata[depth], medians[depth][case]
        expected = dict(n=n, batch=batch, depth=depth, hoist=int(hoist), r=case.r, b=case.b,
                        fixed=int(case.fixed), share=int(case.share), gather_width=case.gather_width,
                        rotations=timing["rotations"], offsets=timing["offsets"],
                        slots=meta["logical_slots"], ring_dimension=meta["ring_dimension"])
        if case.shifted:
            expected["shifted"] = 1
        if (any(int(row[k]) != v for k, v in expected.items()) or row["openfhe"] != meta["openfhe"]
                or any(timing[k] != expected[k] for k in ("n", "batch", "depth"))
                or not 0 <= float(row["max_abs_error"]) < 1e-6):
            raise ValueError("storage run does not match timing")
        sizes = {k: int(row[k]) for k in ("rotation_key_bytes", "input_bytes",
                                           "output_bytes_each", "output_bytes_total")}
        if (min(sizes.values()) <= 0 or sizes["output_bytes_total"] != 3*sizes["output_bytes_each"]
                or name in result and any(sizes[k] != result[name][k] for k in sizes)):
            raise ValueError("inconsistent byte counts")
        result[name] = dict(schedule=name, **expected, **sizes,
                            key_mib=sizes["rotation_key_bytes"] / 2**20,
                            median_ms=timing["median_ms"], q1_ms=timing["q1_ms"],
                            q3_ms=timing["q3_ms"])
    if len(observed) != 2 * len(schedules):
        raise ValueError("incomplete storage runs")
    return [result[name] for name in schedules]


def figure(data):
    """Separate axes for the two CKKS contexts. Use a stable label order."""
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 462" role="img">',
              '<title>Median CPU time versus serialized rotation key size</title>',
              '<rect width="960" height="462" rx="10" fill="#f8fafc"/>',
              '<g font-family="Helvetica,Arial,sans-serif" font-size="13" fill="#192e43">']
    def label(x, y, title, size=13, align="start", weight=400):
        pieces.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}"'
                      f' font-weight="{weight}">{title}</text>')
    label(24, 31, "Online latency and rotation key storage", 21, weight=700)
    label(24, 54, "Lower left is better. Each panel uses its own axes. Whiskers span the middle 50% of paired CPU times.", 14)
    labels = ("Independent b=8", "Shared b=8", "Shared b=13", "Shared b=16",
              "Unreplicated", "Direct conversion", "Grouped conversion")
    for panel, (title, series, offset) in enumerate((
            ("64 features · ordinary · depth 1", data[:4], 0),
            ("BERT · hoisted · depth 2", data[4:], 4))):
        left = 77 + 472 * panel
        label(left-52, 88, title, 17, weight=700)
        label(left-52, 107, "ms")
        # Leave a margin for end points and use four equally spaced intervals.
        limits = []
        for low, high in [(min(r["key_mib"] for r in series), max(r["key_mib"] for r in series)),
                          (min(r["q1_ms"] for r in series), max(r["q3_ms"] for r in series))]:
            span = max(high - low, 1)
            step = 10**math.floor(math.log10(span / 3))
            step *= math.ceil(span / (3*step))
            start = math.floor((low - .08*span) / step) * step
            count = math.ceil((high + .08*span - start)/step)
            limits.append((start, count, step))
        for dim, (start, count, step) in enumerate(limits):
            for k in range(count+1):
                value = start+k*step
                if dim == 0:
                    x = left + 360*k/count
                    path = f"M{x} 114v160"
                    label(x, 293, f"{value:g}", align="middle")
                else:
                    y = 274-160*k/count
                    path = f"M{left} {y}h360"
                    label(left-10, y+4, f"{value:g}", align="end")
                pieces.append(f'<path d="{path}" stroke="#d8e1eb"/>')
        label(left+180, 314, "Serialized rotation keys (MiB)", 14, "middle")
        (x0, nx, dx), (y0, ny, dy) = limits
        def height(ms):
            return 274 - 160*(ms-y0)/(ny*dy)
        for i, r in enumerate(series):
            x = left + 360*(r["key_mib"]-x0)/(nx*dx)
            y = height(r["median_ms"])
            a, b = height(r["q1_ms"]), height(r["q3_ms"])
            color = ("#3a628c", "#a54c21", "#007865", "#674b94")[i]
            pieces.append(f'<path d="M{x} {a}V{b} M{x-5} {a}h10 M{x-5} {b}h10"'
                          f' stroke="{color}" stroke-width="2"/>')
            pieces.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
            label(x+8, y-5, str(i+1), weight=700)
            yl = 343 + i*24
            pieces.append(f'<circle cx="{left-41}" cy="{yl-5}" r="5" fill="{color}"/>')
            label(left-27, yl, f"{i+1}   {labels[i+offset]}", 14)
            label(left+250, yl, f'{r["key_mib"]:.1f} MiB', 14, "end")
            label(left+360, yl, f'{r["median_ms"]:.1f} ms', 14, "end")
    label(24, 447, "One thread. Keys serialized per plan in fresh processes. Paired timings use the union of keys within each study.")
    return "\n".join(pieces) + "</g></svg>\n"


def audit_storage(root, output, pilot, hoisted):
    metadata = {d: json.loads((root / f).read_text()) for d, f in
                [(1, "phase2/pilot.json"), (2, "phase7/bert.json")]}
    with (root / "phase8/storage.csv").open(newline="") as stream:
        data = validate_storage(csv.DictReader(stream), metadata, {1: pilot, 2: hoisted})
    with (output / "storage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    (output / "storage.svg").write_text(figure(data), encoding="utf-8")
    print("Storage: validated two independent evaluations for", len(data), "plans")
