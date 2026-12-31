"""Draw paired conditional intervals for the five changed deployments."""
import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

from .profiles import ROOT


def plot(dest,analysis,diagnostics):
    with (analysis/"paired.csv").open() as f:
        cases = {r["name"]:r for r in csv.DictReader(f) if r["base"]=="latest"
                 and r["candidate"]=="robust" and r["service"]!="same"}
    with (diagnostics/"deployment.csv").open() as f:
        full = {(r["name"],int(r["repeat"])):r for r in csv.DictReader(f)}
    height = 238+len(cases)*69
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" '
           f'width="1160" height="{height}" font-family="Arial, sans-serif">',
           '<title>Measured savings for robust search against the latest calibration</title>',
           '<rect width="100%" height="100%" fill="#fafbfd"/>']
    def label(x,y,t,size=15,weight=400,anchor="start",color="#233649"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(t)}</text>')
    def line(x1,y1,x2,y2,stroke,width=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{stroke}" stroke-width="{width}"/>')
    def dot(x,y,color):
        svg.append(f'<circle cx="{x}" cy="{y}" fill="{color}" r="5"/>')
    label(30,39,"How much does robust search save over 100 calls?",26,700)
    label(30,68,"Latest minus robust in milliseconds. Positive values favor robust search.",16)
    colors = ["#155fb0","#ba501a"]
    for i,k in enumerate(("First run","Clean replay")):
        dot(850+130*i,62,colors[i])
        label(865+130*i,68,k,15,600)
    bottom = height-104
    for i,name in enumerate(cases):
        y = 154+i*69
        label(30,y+6,name,16,600)
        line(30,y+34,1130,y+34,"#e2e8ef")
    for j,title in enumerate(("Backend setup + calls","Also charge compilation and validation")):
        left = 194+490*j
        label(left,111,title,18,700)
        def scale(value):
            if not -1000<=value<=2000:
                raise ValueError("update the plot domain")
            return round(left+(value+1000)*.14,2)
        for v in range(-1000,2001,500):
            x = scale(v)
            line(x,122,x,bottom,"#687f96" if v==0 else "#d9e3eb",2 if v==0 else 1)
            label(x,bottom+23,str(v),13,600 if v==0 else 400,"middle")
        for i,(name,row) in enumerate(cases.items()):
            for rep,color in enumerate(colors):
                d = full[name,rep]
                values = ([row[f"service_{k}_{rep}_ns"] for k in ("lo","saving","hi")] if not j
                          else [d[k] for k in ("lo","deployed_saving_ns","hi")])
                x1,x,x2 = (scale(float(t)/1e6) for t in values)
                y = 144+i*69+rep*20
                line(x1,y,x2,y,color,2.5)
                for edge in (x1,x2):
                    line(edge,y-4,edge,y+4,color,1.5)
                dot(x,y,color)
    label(30,bottom+60,"Points use paired median differences. Intervals resample 15 pairs and hold one-time costs fixed.",15)
    label(30,bottom+83,"Only different deployments are shown. Both runs used the same machine.",15)
    with dest.open("x") as f:
        f.write("\n".join([*svg,"</svg>"])+"\n")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--analysis",type=Path,default=ROOT/"analysis")
    ap.add_argument("--diagnostics",type=Path,default=ROOT/"diagnostics")
    args = ap.parse_args()
    plot(args.dest,args.analysis,args.diagnostics)
