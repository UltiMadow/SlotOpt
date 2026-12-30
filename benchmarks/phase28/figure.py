"""Render paired median savings for the predeclared and supplemental comparisons."""
import csv
from pathlib import Path
import sys

from .calibrate import ROOT
from .transfer import OUT


def render():
    with (ROOT/"analysis/paired.csv").open() as f:
        main = [r for r in csv.DictReader(f) if r["baseline"] == "post"]
    with (OUT/"paired.csv").open() as f:
        transfer = [r for r in csv.DictReader(f) if r["online"] != "same"]
    colors = ["#006d73","#8046a5"]
    ink, hint = "#152f46", "#53697b"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="820" viewBox="0 0 960 820" role="img">',
           '<title>Paired online savings for context-aware layout selection</title>',
           '<desc>Two environments, one host. In the primary group 8 wins and 4 identical deployments. '
           'In the supplemental group 3 wins and 15 identical deployments.</desc>',
           '<rect width="960" height="820" fill="#fff"/>',
           '<g font-family="Segoe UI, DejaVu Sans, sans-serif">']

    def text(x,y,word,size=14,weight=400,col=ink,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{word}</text>')

    def line(a,b,c,d,color,width=1):
        svg.append(f'<path d="M{a} {b} L{c} {d}" stroke="{color}" stroke-width="{width}"/>')

    text(32,42,"When does choosing the context change the layout?",26,700)
    text(32,73,"Online time saved per input by the joint plan chosen for 100 calls",17,col=hint)
    for i,label in enumerate(["First run", "Repeat"]):
        x = 32+i*140
        line(x,106,x+26,106,colors[i],4)
        text(x+34,111,label,14,600,colors[i])
    text(332,111,"Each dot is the median paired saving divided by median baseline time.",14,col=hint)
    x0,scale = 264,11
    for k in range(0,51,10):
        x = x0+k*scale
        line(x,143,x,733,"#d6e0e6" if k else "#8499ac")
        text(x,139,f"{k}%",13,400,hint,"middle")
    text(864,139,"Depth",13,400,hint,"middle")
    with (ROOT/"analysis/costs.csv").open() as f:
        depth = {(r["name"],r["policy"]):r["depth"] for r in csv.DictReader(f)}
    y = 151
    for group,rows,title in [
            (0,main,"Primary   /   Select at depth 4, then shrink   ·   12 DAGs"),
            (1,transfer,"Supplement   /   Start at the shallowest feasible depth   ·   3 of 18 DAGs differ")]:
        svg.append(f'<rect x="24" y="{y}" width="912" height="30" rx="3" fill="#eef3f6"/>')
        text(33,y+21,title,15,650)
        y += 50
        for r in rows:
            name = r["name"]
            text(34,y+5,name,14,550)
            ds = ([r["shallow_depth"],r["joint_depth"]] if group else
                  [depth[name,k] for k in ("post","joint100")])
            text(864,y+5," → ".join(ds),14,500,hint,"middle")
            if r["online"]=="same":
                text(x0+12,y+5,"Identical deployment",13,400,hint)
            else:
                for i,color in enumerate(colors):
                    cy = y+5*(2*i-1)
                    saving = float(r[f"fraction_{i}"])*100
                    x = round(x0+scale*saving,2)
                    line(x0,cy,x,cy,color,2)
                    svg.append(f'<circle cx="{x}" cy="{cy}" r="4" fill="{color}"/>')
            y += 32
    text(32,766,"The 15 other supplemental DAGs emitted identical deployments. Depth labels show baseline → joint.",14,col=hint)
    text(32,794,"One warmup and 15 paired inputs per environment. Per-case intervals and setup times are in the CSV files.",14,col=hint)
    return "\n".join([*svg,"</g>","</svg>",""])


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf8") as f:
        f.write(render())
