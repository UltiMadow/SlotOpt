"""Draw the actual 64-slot trace from the published upstream case."""

import json
from pathlib import Path

from slotopt.demand import slot_demand
from .analysis import decode


def render(example):
    g = decode(example["original"]["target"])
    need = slot_demand(g)
    if g.width!=64 or g.outputs!=(12,) or g.ops[4].kind!="mask" or g.ops[11].kind!="mask":
        raise ValueError("expected the 64-slot double reduction")
    ink, dim, active, zero, spare = "#152844","#4d6078","#007369","#ac5425","#e1e7ee"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 458" role="img">',
           '<title>Backward slot demand for Rotom sum twice</title>',
           '<desc>The later mask needs slots 0 and 32. After propagating back through three '
           'rotations and sums, exactly the multiples of four are read at the first mask.</desc>',
           '<rect width="1040" height="458" fill="white"/>',
           '<g font-family="Arial, Helvetica, sans-serif">']

    def text(x,y,s,size=15,color=ink,bold=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" '
                   f'fill="{color}">{s}</text>')

    def cell(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>')

    text(30,39,"Which intermediate slots can affect the result?",25,ink,700)
    text(30,68,"Rotom   /   4 × 8 × 2 tensor   /   two reductions   /   64 physical slots",16,dim)
    for x,c,t in [(30,active,"Required value"),(238,zero,"Required public zero"),
                  (491,spare,"No downstream read")]:
        cell(x,94,15,15,c)
        text(x+23,107,t)
    for j in range(0,64,4):
        text(210+12*j,143,str(j),13,dim)
    for i,(reg,label) in enumerate([(12,"Public output"),(11,"Before final mask"),
                                     (9,"Before shift 16"),(7,"Before shift 8"),
                                     (5,"Before shift 4"),(4,"Before first mask")]):
        y = 156+i*38
        text(30,y+15,f"r{reg}",14,dim,600)
        text(69,y+15,label,14,ink,600 if reg in (4,5) else 400)
        for j in range(64):
            color = active if j in need[reg] else spare
            if reg==12 and not g.ops[11].weights[j]:
                color = zero
            cell(210+12*j,y,10,21,color)
        text(991,y+16,str(len(need[reg])),15,ink,600)
    if need[4]!=need[5] or need[5]!=frozenset(range(0,64,4)):
        raise ValueError("unexpected slot trace")
    text(30,414,"The first mask keeps exactly the 16 slots needed later. Removing it preserves every public slot.",17,active,600)
    text(30,440,"Removing the final mask instead changes slot 4 for an input with only feature 1 set to one.",15,dim)
    return "\n".join(svg+["</g></svg>"])+"\n"


if __name__=="__main__":
    example = json.loads(Path("results/phase23/unary-sum-twice.json").read_text())
    print(render(example),end="")
