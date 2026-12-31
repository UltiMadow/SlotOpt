"""Draw the two real hidden cuts from the sealed 16-slot rejoin."""
import argparse
from pathlib import Path

from slotopt.shared import Limit, parse, _options
from ..blind import inputs,sealed


def render(dest):
    key = "join-16-2/interleaved"
    item = inputs("held")[key]
    src,t = item["src"],item["target"]
    record = sealed("held")[key]["results"]["full"]
    ends = record["cuts"]
    wrong = next(_options(src,parse(src,t,Limit()),Limit(),True))
    labels = ["A","B","D","E","C","F","Y = D + C"]
    xy = [(230,240),(490,161),(753,234),(753,112),(490,308),(490,425),(1005,275)]
    blue,teal,dark = "#124c8c","#096651","#183450"
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="615" '
         'viewBox="0 0 1160 615" font-family="Arial, sans-serif">',
         '<title>Verified boundaries for the interleaved join</title>',
         '<defs><marker id="arr" markerWidth="9" markerHeight="7" refX="8" refY="3.5" '
         'orient="auto"><path d="M0 0L9 3.5L0 7Z" fill="#587087"/></marker></defs>',
         '<rect width="1160" height="615" fill="#f6f9fc"/>']
    def text(x,y,title,size=17,weight=400,col=dark,anchor="start"):
        s.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" '
                 f'font-weight="{weight}" text-anchor="{anchor}">{title}</text>')
    text(28,38,"Two shared boundaries in a 125-instruction program",26,700)
    text(28,67,"Each label maps the original register to the verified execution order.",17)
    text(15,245,"Input X",18,700)
    for path in ("M103 240H132","M325 240H353V161H392","M353 240V308H392","M353 308V425H392",
                 "M585 161H618V112H655","M618 161V234H655","M848 234H873V256H907","M585 308H876V294H907"):
        s.append(f'<path d="{path}" fill="none" stroke="#587087" stroke-width="2.5" marker-end="url(#arr)"/>')
    for i,((x,y),label,end) in enumerate(zip(xy,labels,ends,strict=True)):
        ink = teal if i in (3,5,6) else blue if i<2 else dark
        fill = "#ddf6ed" if ink==teal else "#e2effe" if ink==blue else "white"
        s.append(f'<rect x="{x-95}" y="{y-39}" width="190" height="78" rx="10" '
                 f'fill="{fill}" stroke="{ink}" stroke-width="1.6"/>')
        text(x,y-7,label,19,700,ink,"middle")
        text(x,y+21,f'r{end} → r{record["mapping"][end]}',18,500,ink,"middle")
    text(915,107,"Public results",18,700,teal)
    text(915,133,"Y, E, F in that order",16)
    text(30,510,"Why the latest common ancestors fail",21,700)
    for i,y in enumerate((546,577)):
        v = wrong[i]
        _,parent,k = t["ops"][v-1]
        text(32,y,f'{labels[i]}   •   r{v} rotates r{parent} by {k}. Some reads of r{ends[i]} bypass this rotation.',18)
    with dest.open("x") as f:
        f.write("\n".join([*s,"</svg>"])+"\n")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest",type=Path)
    render(ap.parse_args().dest)
