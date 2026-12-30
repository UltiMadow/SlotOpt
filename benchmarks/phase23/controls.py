"""Calibration only. Keep these results outside the Rotom development pool."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.phase22.design import candidates
from benchmarks.polynomials import difference
from slotopt.bridge import VerifiedPlan
from slotopt.copies import export_copies
from slotopt.dag import source_for
from slotopt.validation import validate
from .analysis import study
from .design import ROOT, WHEEL, check


def pair(mask):
    """Fixed four-element example, with and without the complementary branch."""
    src = source_for(4,1,[([[1,1,0,0],[0,0,1,1]],0), ("square",1),
                          ([[0.5,0.25]],2)], [3])
    src["outputs"][0]["slots"] = [0]*16
    slots = [0,"zero" if mask else "any",1,"zero" if mask else "any"]*4
    ops = [["rotate",0,1], ["add",0,1]]
    if mask:
        ops.append(["mask",2,[1,0,1,0]*4])
    ops.append(["square",len(ops)])
    sq = len(ops)
    ops.append(["mul",sq,[0.5,0,0.25,0]*4])

    def sum_four(x):
        i = len(ops)
        ops.extend([["rotate",x,2],["add",x,i+1],["rotate",i+2,1],["add",i+2,i+3]])
        return i+4

    out = sum_four(sq+1)
    proof = dict(version=2,blocks=[dict(end=sq-1,slots=slots,tags=[]),
                                 dict(end=sq,slots=slots,tags=[]),
                                 dict(end=out,slots=[0]*16,tags=[[1,0,2,0]*4])])
    program = dict(version=1,width=16,ops=ops,outputs=[out])
    single = deepcopy((src,program,proof))
    src["nodes"].append(dict(op="linear",args=[2],weights=[[1,1]]))
    src["outputs"].append(dict(node=4,slots=[0]*16))
    program["outputs"].append(sum_four(sq))
    return single, (src,program)


def fixtures():
    saved = json.loads(Path("results/phase22/selection.json").read_text())["cases"]
    result = {}
    for name in ("copies8","copies128","union8"):
        base = next(c for p,c,*_ in candidates(name) if p=="demand")
        plan = VerifiedPlan.from_case(base)
        if plan.ids != tuple(saved[name]["demand"][k] for k in ("source","program","witness")):
            raise AssertionError("historical digest mismatch")
        s,t,w = deepcopy(base)
        counts = []
        for b in w["blocks"][:2]:
            counts.append(b["slots"].count("any"))
            b["slots"] = ["zero" if x=="any" else x for x in b["slots"]]
        other = VerifiedPlan.from_case((s,t,w))
        if other.ids[:2] != plan.ids[:2]:
            raise AssertionError("changed instructions")
        result[name] = dict(stronger=counts,work=[plan.work,other.work])
    k = (np.arange(8)[None,:]-np.arange(8)[:,None])%8
    src,t,w = export_copies(np.isin(k,[0,2,3]).astype(int),[(k//2%2==0).astype(int)],1,2,relax=True)
    plan = VerifiedPlan.from_case((src,t,w))
    if difference(src,t):
        raise AssertionError("base collision fixture")
    for block in w["blocks"][:2]:
        block["slots"] = ["zero" if s=="any" else s for s in block["slots"]]
    verdict = validate(src,t,w)
    first = w["blocks"][0]
    ops = [op for op in t["ops"][:first["end"]] if op[0]=="mul"]
    for k,op,tags in zip([0,2,3,4,6,7],ops,first["tags"],strict=True):
        for p in range(32):
            if first["slots"][(p-(k-k%2))%32]=="zero":
                op[2][p] = tags[p] = 0
    after = VerifiedPlan.from_case((src,t,w))
    if verdict.status!="REJECT" or difference(src,t) or plan.graph.counts()!=after.graph.counts():
        raise AssertionError("collision control")
    result["overlap8"] = dict(relabel=verdict.detail,folded=vars(after.graph.counts()))
    k = (np.arange(16)[None,:]-np.arange(16)[:,None])%16
    for name,support in (("even", k//4%2==0),("three",k<12),("dense",k<16)):
        result[name] = {}
        for layout,relax in (("periodic",False),("shift2",False),("shift4",False),("shift4",True)):
            case = export_copies((k<3).astype(int),[support.astype(int)],1,2,layout,relax=relax)
            if difference(*case[:2]):
                raise AssertionError("16-wide control")
            c = VerifiedPlan.from_case(case).graph.counts()
            result[name]["demand" if relax else layout] = [c.products,c.rotations]
    for mask in (False,True):
        single,both = pair(mask)
        bad = deepcopy(single[1])
        bad["ops"][0][-1] = 3
        if difference(*single[:2]) or not difference(single[0],bad):
            raise AssertionError("grouped control")
        delta = difference(*both)
        if bool(delta) == mask:
            raise AssertionError("branch control")
        result["strict" if mask else "loose"] = dict(checker=validate(*single).detail,
            second=str(delta),wrong_rotation=str(difference(single[0],bad)))
    return result


def structure():
    from safetensors import safe_open
    model = Path("artifacts/bert/model.safetensors")
    matrix = Path("artifacts/bcsstk01.mtx.gz")
    check(model,"bert")
    check(matrix,"matrix")
    matrices = {}
    with safe_open(str(model),framework="np") as f:
        for key in f.keys():
            if key.startswith("bert.encoder.layer.") and key.endswith(".weight"):
                a = f.get_tensor(key)
                if a.ndim==2:
                    matrices[key] = [list(a.shape),int((a==0).sum())]
    with gzip.open(matrix,"rt") as f:
        if f.readline().split() != "%%MatrixMarket matrix coordinate real symmetric".split():
            raise ValueError("symmetric Matrix Market expected")
        n,m,nnz = map(int,f.readline().split())
        a = np.zeros((n,m))
        lines = list(f)
        if (n,m,nnz)!=(48,48,len(lines)):
            raise ValueError("matrix size")
        for line in lines:
            i,j,w = line.split()
            i,j = int(i)-1,int(j)-1
            a[i,j] = a[j,i] = float(w)
    i,j = np.nonzero(a)
    return dict(bert=matrices, bcsstk01=dict(shape=[n,m],stored=nnz,nnz=len(i),
                occupied={str(d):len(set((j-i)%d)) for d in (n,64)}))


def relayouts():
    from benchmarks.rotom_relayout import exercise, samples, Unsupported
    history = json.loads(Path("results/phase21/rotom.json").read_text())["cases"]
    rows = []
    for spec,old in zip(samples(),history,strict=True):
        try:
            (src,t,_),plan = exercise(*spec)
        except Unsupported as e:
            if old["status"]!="UNSUPPORTED":
                raise
            rows.append(dict(status="UNSUPPORTED",reason=str(e)))
            continue
        if plan.program_id != old["program"]:
            raise AssertionError("conversion digest mismatch")
        data = study(dict(src=src,target=t,origins={}))
        rows.append(dict(status="EXACT",program=plan.program_id,masks=len(data["masks"]),
                         safe=sum(m["difference"] is None for m in data["masks"]),
                         demand=len(data["policies"]["A"]["edits"])))
    return rows


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT.resolve()),str(WHEEL.resolve())]
    print(json.dumps(dict(fixtures=fixtures(),structure=structure(),relayouts=relayouts()),
                     sort_keys=True,indent=2))
