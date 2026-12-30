"""Reproduce the paired-interval plot and the separate operation breakdown."""
import argparse
from collections import defaultdict
from math import ceil, floor
from pathlib import Path
from statistics import median

from benchmarks.phase26.study import output_csv
from slotopt.replay import load
from .design import DATA, H, P
from .report import read


def components(rows, decisions):
    totals = defaultdict(int)
    calls = defaultdict(int)
    ops = ("square", "rotate", "mul", "add")
    for r in rows:
        if not 0 <= float(r["max_abs"]) <= H["tolerance"]:
            raise ValueError("trace error")
        op = r["op"]
        k = (r["name"], r["policy"], int(r["pair"]))
        if op != "precompute":
            calls[k] += int(r["calls"])
        group = "rotate" if op in ("precompute", "fast_rotate") else op
        if group not in ops:
            raise ValueError("unexpected operation")
        totals[k, group] += int(r["elapsed_ns"])
    result = []
    for name, record in decisions.items():
        data = {"name":name}
        for op in ops:
            series = {}
            for key in ("seed", "J"):
                counts = record["policies"][key]["counts"]
                expected = sum(counts[t] for t in ("squares","rotations","masks","products","additions"))
                series[key] = []
                for i in range(H["paired_rounds"]):
                    k = name, key, i
                    if calls[k] != expected:
                        raise ValueError("incomplete operation trace")
                    series[key].append(totals[k, op])
                data[key+"_"+op+"_ns"] = median(series[key])
            data["delta_"+op+"_ns"] = median(j-s for j,s in zip(series["J"], series["seed"], strict=True))
        result.append(data)
    if len(calls) != 2*len(decisions)*H["paired_rounds"]:
        raise ValueError("extra trace data")
    return result


def chart(data):
    rows = [r for r in data if r["baseline"] == "seed"]
    low = min(0, floor(min(float(r["lo_ns_"+k])/2e6 for r in rows for k in "01"))*2)
    high = max(2, ceil(max(float(r["hi_ns_"+k])/2e6 for r in rows for k in "01"))*2)
    height = 288+len(rows)*29
    inks = ("#116a75", "#8644a0")
    neutral = "#4c637c"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
           f'viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc">',
           '<title id="title">Paired online savings of J relative to the Rotom graph</title>',
           '<desc id="desc">First and repeat medians and 95% intervals. Positive means faster.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Segoe UI,DejaVu Sans,sans-serif">']

    def text(x, y, label, size=14, color="#16324c", weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def x(v):
        return round(172+(v-low)*586/(high-low), 2)

    def line(a, b, c, d, color, width=1):
        out.append(f'<path d="M{a} {b} L{c} {d}" stroke="{color}" stroke-width="{width}"/>')

    text(30, 39, "Does a shallower program run faster?", 26, weight=700)
    text(30, 70, "Original time minus J time, in ms per encrypted evaluation. Positive values favor J.", 16)
    for i, label in enumerate(["First run", "Repeat"]):
        a = 30+i*136
        line(a, 101, a+26, 101, inks[i], 3)
        text(a+34, 106, label, color=inks[i], weight=600)
    text(335, 106, "Dots show paired medians. Bars show 95% bootstrap intervals.", color=neutral)
    text(30, 144, "n / g / batch", color=neutral)
    text(790, 144, "Across runs", color=neutral)
    for t in range(low, high+1, 2):
        text(x(t), 144, str(t), 13, neutral, anchor="middle")
        line(x(t), 152, x(t), height-74, "#778a9c" if not t else "#e6ecf2", 2 if not t else 1)
    y = 154
    for template, title in zip(P["templates"], ("Squared sum, even rows", "Residual, two slices"), strict=True):
        out.append(f'<rect x="24" y="{y}" width="910" height="28" rx="3" fill="#eef3f8"/>')
        text(32, y+20, title, 15, weight=700)
        y += 44
        for row in rows:
            if not row["name"].startswith(template+"-"):
                continue
            text(32, y+5, " / ".join(row["name"].split("-")[1:]), 14)
            for k, ink in enumerate(inks):
                cy = y-4+8*k
                l, m, h = [x(float(row[f"{v}_ns_{k}"])/1e6) for v in ("lo","paired","hi")]
                line(l, cy, h, cy, ink, 2)
                out.append(f'<circle cx="{m}" cy="{cy}" r="3.8" fill="{ink}"/>')
            status = row["result"]
            text(790, y+5, {"win":"Faster", "loss":"Slower", "uncertain":"Uncertain"}[status],
                 14, "#9f421d" if status == "loss" else neutral, 600 if status == "loss" else 400)
            y += 29
    text(30, height-38, "A direction must hold across both intervals. Only eligible cases are timed.", 14, neutral)
    text(30, height-15, "Primary comparison against fusion (F) omitted here because F and J emit identical programs.", 14, neutral)
    return "\n".join(out+["</g>", "</svg>", ""])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--analysis", type=Path, default=DATA/"analysis")
    ap.add_argument("--trace", type=Path, default=DATA/"trace.csv")
    args = ap.parse_args()
    decisions = load(DATA/"first"/"selection.json")["selection"]
    results = components(read(args.trace), decisions)
    args.dest.mkdir(parents=True, exist_ok=False)
    output_csv(args.dest/"components.csv", results)
    with (args.dest/"paired.svg").open("x") as f:
        f.write(chart(read(args.analysis/"paired.csv")))
