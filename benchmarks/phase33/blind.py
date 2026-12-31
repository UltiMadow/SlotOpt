"""Blind recovery, with one deterministic record per scheduled attempt."""
import argparse
from pathlib import Path

from benchmarks.phase28.calibrate import save
from benchmarks.phase28.design import checksum
from benchmarks.polynomials import difference
from slotopt.contextual import digest
from slotopt.relayout import recover as legacy
from slotopt.replay import load
from slotopt.shared import NoWitness, Unknown, recover, replay
from .design import ROOT, SPEC, designs, signatures


def run(src,t,method,cuts=None):
    sid = digest(src)
    if method=="legacy":
        try:
            p,triple = legacy(src,t,expected_source=sid,budget=SPEC["work"])
        except ValueError as exc:
            return dict(status="unavailable",reason=str(exc))
        return dict(status="accepted",ids=list(p.ids),cuts=list(p.ends),work=p.work,
                    mapping=list(range(len(t["ops"])+1)),original=digest(t),
                    trials=1,evidence=triple[2])
    try:
        r = recover(src,t,expected_source=sid,mode=method,cuts=cuts,
                    budget=SPEC["work"],candidates=SPEC["search"])
    except Unknown as exc:
        return dict(status="unknown",reason=str(exc))
    except NoWitness as exc:
        return dict(status="no_witness",reason=str(exc))
    return r.record() | dict(status="accepted")


def confirm(src,t,record):
    if record["status"]!="accepted":
        return
    p = replay(src,t,record,expected_source=digest(src),budget=SPEC["work"])
    ids = record["mapping"]
    ops = [None]*len(t["ops"])
    for v,(op,a,b) in enumerate(t["ops"],1):
        ops[ids[v]-1] = [op,ids[a],ids[b] if op=="add" else b]
    scheduled = dict(version=1,width=p.graph.width,ops=ops,outputs=list(p.graph.outputs))
    if digest(scheduled)!=p.program_id or difference(src,scheduled) is not None:
        raise ValueError("accepted execution differs from source")


def inputs(split):
    f = ROOT/split/"flat.json"
    flat = load(f)
    expected = [k+"/"+order for k,*_ in designs(split) for order in SPEC["schedules"]]
    if list(flat)!=expected:
        raise ValueError("missing planned attempt")
    return flat


def select(split,dest):
    if split=="held":
        from .freeze import verify
        verify()
    records = {}
    for key,row in inputs(split).items():
        if "failure" in row:
            records[key] = row
            continue
        src,t = row["src"],row["target"]
        if difference(src,t) is not None:
            records[key] = dict(failure="original polynomial mismatch")
            continue
        result = {}
        for method in SPEC["methods"]:
            r = run(src,t,method)
            confirm(src,t,r)
            result[method] = r
        records[key] = dict(signatures=signatures(src,t),results=result)
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"decisions.json",dict(split=split,flat=checksum(ROOT/split/"flat.json"),
         lock=checksum(ROOT/"lock.json") if split=="held" else None,records=records))
    with (dest/"sealed.sha256").open("x") as f:
        f.write(checksum(dest/"decisions.json")+"\n")
    print(len(records),"attempts sealed",checksum(dest/"decisions.json"))


def sealed(split):
    if split=="held":
        from .freeze import verify
        verify()
    folder = ROOT/(split+"-blind")
    f = folder/"decisions.json"
    if checksum(f)!=(folder/"sealed.sha256").read_text().strip():
        raise ValueError("unsealed or changed decisions")
    decisions = load(f)
    if (decisions["split"]!=split or decisions["flat"]!=checksum(ROOT/split/"flat.json")
            or (split=="held" and decisions["lock"]!=checksum(ROOT/"lock.json"))):
        raise ValueError("wrong split, lock or input")
    return decisions["records"]


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split",choices=["dev","held"])
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    select(args.split,args.dest)
