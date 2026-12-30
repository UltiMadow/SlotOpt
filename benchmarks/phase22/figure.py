"""Render the specified paired comparisons from both CSV archives as SVG."""

import csv
from html import escape
from pathlib import Path


ROWS = (
    ("copies8", "strict", "8 · strict four-copy"),
    ("copies8", "shift2", "8 · hand two-copy"),
    ("copies128", "strict", "128 · strict four-copy"),
    ("copies128", "shift2", "128 · hand two-copy"),
    ("union8", "strict", "8 · both consumers"),
    ("fork8", "greedy", "8 · greedy"),
    ("fork8", "unshared", "8 · fixed, no reuse"),
    ("fork128", "greedy", "128 · greedy"),
    ("fork128", "unshared", "128 · fixed, no reuse"),
)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {(r["name"], r["baseline"]): r for r in csv.DictReader(stream)}


def render(root):
    series = [read(d / "contrasts.csv") for d in (root, root/"repeat")]
    a, b, ink, muted = "#00756b", "#97431b", "#12253f", "#536782"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 680" role="img">',
             '<title>Paired median online savings by control, in milliseconds</title>',
             '<desc>Demand pruning beats strict four-copy, but loses to a two-copy layout. '
             'Reusing physical operations helps both fork sizes.</desc>',
             '<rect width="1050" height="680" fill="white"/>',
             '<g font-family="Arial, Helvetica, sans-serif">']

    def label(x, y, s, size=15, color=ink, weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        parts.append(f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{y1}" y2="{y2}" '
                     f'stroke="{color}" stroke-width="{width}"/>')

    def x(v):
        return 362+8.2*float(v)

    label(32, 39, "Where does the online time go?", 27, ink, 700)
    label(32, 69, "Control minus selected program, in ms. Positive values favor the selected program.", 16, muted)
    label(32, 105, "Width · control", 14, muted, 700)
    for tick in range(-10, 51, 10):
        label(x(tick), 105, str(tick), 13, muted, 400, "middle")
        line(x(tick), 115, x(tick), 599, "#8091a7" if tick == 0 else "#e2e9f1", 1.5)
    label(903, 105, "First", 14, a, 700, "end")
    label(1013, 105, "Repeat", 14, b, 700, "end")
    for i, (name, ctl, title) in enumerate(ROWS):
        y = 168+i*47+(34 if i >= 5 else 0)
        if i in (0, 5):
            group = "DEMAND PRUNING" if i == 0 else "FRONTIER DP"
            label(32, y-31, group, 13, muted, 700)
        label(32, y+5, title)
        for j, color in enumerate((a, b)):
            data = series[j][name, ctl]
            mid = float(data["paired_median_ms"])
            xx, yy = x(mid), y-6+j*12
            lo, hi = x(data["low_ms"]), x(data["high_ms"])
            line(lo, yy, hi, yy, color, 2)
            for tail in (lo, hi):
                line(tail, yy-3, tail, yy+3, color)
            if j == 0:
                parts.append(f'<circle cx="{xx:.1f}" cy="{yy}" r="4" fill="{color}"/>')
            else:
                parts.append(f'<rect x="{xx-4:.1f}" y="{yy-4}" width="8" height="8" fill="{color}"/>')
            value = "same" if int(data["identical"]) else f"{mid:+.2f}"
            label(903+j*110, y+5, value, 15, color, 700, "end")
    line(32, 612, 1018, 612, "#cdd6e3")
    label(32, 638, "Dots and squares show median paired savings. Whiskers show 95% paired bootstrap intervals over 15 rounds.", 14, muted)
    label(32, 661, "Same indicates one shared program digest. The repeat uses a fresh Python environment on the same machine.", 14, muted)
    return "\n".join(parts+["</g></svg>", ""])


if __name__ == "__main__":
    print(render(Path("results/phase22")), end="")
